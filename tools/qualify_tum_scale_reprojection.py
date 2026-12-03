"""Validate two frozen TUM RGB-D cohorts and emit qualified VGGT camera inputs."""

from argparse import ArgumentParser
from hashlib import sha256
import io
import json
import os
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np
from PIL import Image

from audit_vggt_tum_scale_archives import HashingArchive
from bind_vggt_tum_dev_rgb import CALIBRATION, MAX_IMAGE_BYTES, calibration, rectify_rgb
from prepare_vggt_tum_cross_camera_dev import camera_to_world


CAMERAS = {"freiburg1_xyz": "freiburg1_plant", "freiburg2_desk": "freiburg2_dishes"}


def write(path, doc):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(doc, file, allow_nan=False, sort_keys=True)
        file.write("\n")


def distort(x, y, coeffs):
    k1, k2, p1, p2, k3 = coeffs
    rr = x*x + y*y
    factor = 1 + k1*rr + k2*rr**2 + k3*rr**3
    return (x*factor + 2*p1*x*y + p2*(rr + 2*x*x),
            y*factor + p1*(rr + 2*y*y) + 2*p2*x*y)


def inverse_rays(k, distortion, stride=4):
    fx, fy, cx, cy = k
    v, u = np.indices((480, 640))[:, ::stride, ::stride].reshape(2, -1)
    expected_x, expected_y = (u - cx) / fx, (v - cy) / fy
    x, y = expected_x.copy(), expected_y.copy()
    for _ in range(30):
        xx, yy = distort(x, y, distortion)
        x += expected_x - xx
        y += expected_y - yy
    xx, yy = distort(x, y, distortion)
    error = float(np.max(np.hypot((xx - expected_x)*fx, (yy - expected_y)*fy)))
    if not error < .02:
        raise ValueError("Original calibrated ray inversion is inaccurate")
    return v, u, np.stack((x, y, np.ones_like(x))), error


def read_depth(raw):
    with Image.open(io.BytesIO(raw)) as image:
        if (image.format != "PNG" or image.size != (640, 480)
                or image.mode not in {"I", "I;16", "I;16B"} or raw[24:26] != bytes((16, 0))):
            raise ValueError("Expected original 16-bit greyscale depth")
        values = np.asarray(image)
        if np.min(values) < 0 or np.max(values) > 65535:
            raise ValueError("Depth value outside the encoded range")
        return values.astype(np.float64) / 5000.0


def reproject(source, target, transform, rays, k, distortion):
    v, u, directions, _ = rays
    depths = source[v, u]
    valid = depths > 0
    points = transform[:3, :3] @ (directions[:, valid] * depths[valid]) + transform[:3, 3, None]
    points = points[:, points[2] > 1e-3]
    z = points[2]
    x, y = distort(points[0] / z, points[1] / z, distortion)
    fx, fy, cx, cy = k
    xy = np.rint(np.stack((x*fx + cx, y*fy + cy)))
    visible = np.isfinite(xy).all(axis=0) & (xy[0] >= 0) & (xy[0] < 640) & (xy[1] >= 0) & (xy[1] < 480)
    u, v = xy[:, visible].astype(np.int64)
    z = z[visible]
    pixels = v * 640 + u
    # Keep the nearest source surface when several points project to one pixel.
    order = np.argsort(z, kind="stable")
    _, selected = np.unique(pixels[order], return_index=True)
    front = order[selected]
    projected, measured = z[front], target[v[front], u[front]]
    known = measured > 0
    threshold = np.maximum(.05, .03*projected)
    difference = projected - measured
    occluded = known & (difference > threshold)
    comparable = known & ~occluded
    agrees = comparable & (np.abs(difference) <= threshold)
    eligible = int(valid.sum())
    count = int(comparable.sum())
    consistent = int(agrees.sum())
    return dict(source_sampled_pixels=int(len(valid)), source_invalid=int((~valid).sum()), source_valid=eligible,
                target_outside_or_behind=eligible-len(z), duplicate_projected_pixels=len(z)-len(front),
                target_invalid=int((~known).sum()), target_occluded=int(occluded.sum()), comparable=count,
                consistent=consistent, median_absolute_error_m=float(np.median(np.abs(difference[comparable]))) if count else None,
                passed=bool(count >= 100 and consistent >= eligible*.25))


def selected_media(path, asset, pairs):
    names = {name for pair in pairs for row in pair for name in row[1:3]}
    if len(names) != 4*len(pairs):
        raise ValueError("Input pairs shared original RGB or depth")
    result = {}
    prefix = "rgbd_dataset_" + asset["sequence"]
    with path.open("rb") as stream:
        bound = HashingArchive(stream)
        with tarfile.open(fileobj=bound, mode="r|gz", bufsize=1 << 20) as tar:
            for member in tar:
                fields = PurePosixPath(member.name).parts
                if len(fields) != 3 or fields[0] != prefix:
                    continue
                name = "/".join(fields[1:])
                if name not in names:
                    continue
                if name in result or not member.isfile() or not 0 < member.size <= MAX_IMAGE_BYTES:
                    raise ValueError("Repeated or invalid selected media")
                with tar.extractfile(member) as file:
                    result[name] = file.read()
        while bound.read(1 << 20):
            pass
    if len(result) != len(names) or (bound.bytes, bound.hash.hexdigest()) != (asset["bytes"], asset["sha256"]):
        raise ValueError("Selected frames or original archive hash differ")
    return result


def reproject_recording(project, asset, pairs, camera, output, step):
    name = asset["sequence"]
    k, dist = CALIBRATION[camera]
    rays = inverse_rays(k, dist)
    selected = selected_media(project / asset["file"], asset, pairs)
    outputs = []
    for ordinal, pair in enumerate(pairs, 1):
        first, second = pair
        depths = [read_depth(selected[frame[2]]) for frame in pair]
        left, right = [camera_to_world(frame[3]) for frame in pair]
        a_to_b, b_to_a = np.linalg.solve(right, left), np.linalg.solve(left, right)
        if not np.allclose(a_to_b @ b_to_a, np.eye(4), rtol=0, atol=1e-9):
            raise ValueError("Relative world-to-camera transforms are not reciprocal")
        directions = [reproject(depths[0], depths[1], a_to_b, rays, k, dist),
                      reproject(depths[1], depths[0], b_to_a, rays, k, dist)]
        result = dict(sequence=name, window=ordinal, world_to_camera=[np.eye(4)[:3].tolist(), a_to_b[:3].tolist()],
                      directions=directions, baseline_m=float(np.linalg.norm(a_to_b[:3, 3])),
                      rgb_sha256=[sha256(selected[x[1]]).hexdigest() for x in pair],
                      depth_sha256=[sha256(selected[x[2]]).hexdigest() for x in pair], state="REPROJECTION_REJECTED")
        if all(value["passed"] for value in directions):
            rgb = [rectify_rgb(selected[x[1]], camera) for x in pair]
            if min(x[1] for x in rgb) >= .95:
                label = f"{name}-pair-{ordinal:02d}-rgb224.npy"
                path = output / label
                with path.open("xb") as stream:
                    np.save(stream, np.stack([x[0] for x in rgb]), allow_pickle=False)
                raw = path.read_bytes()
                result.update(state="REPROJECTION_PASSED", rgb_file=label, rgb_file_sha256=sha256(raw).hexdigest(),
                              rgb_file_bytes=len(raw), intrinsics=calibration(camera)["output_K"])
        outputs.append(result)
        print(json.dumps(dict(sequence=name, pair=ordinal, state=result["state"], directions=directions),
                         allow_nan=False), flush=True)
    return dict(slurm=step, sequence=name, expected=len(outputs),
                passed=sum(x["state"] == "REPROJECTION_PASSED" for x in outputs), original_K=k,
                original_distortion=dist, calibration_source=calibration(camera)["source"], inverse_pixel_error=rays[3],
                depth_units_per_metre=5000, depth_scale_already_corrected=True, model_updates=0, pairs=outputs)


def qualify(project, claim, rank, output, step):
    item = claim["recordings"][rank]
    asset = item["asset"]
    source = (project / item["prior_report"]).read_bytes()
    if sha256(source).hexdigest() != item["prior_report_sha256"]:
        raise ValueError("Timestamp audit result changed")
    previous = json.loads(source)
    name = asset["sequence"]
    if (previous["sequence"], previous["slurm"], previous["archive_sha256"]) != (name, claim["prior_step"], asset["sha256"]):
        raise ValueError("Timestamp audit provenance differs")
    pairs = previous["pairs"]
    if len(pairs) != item["expected_pairs"] or len(pairs) != previous["accepted_pairs"]:
        raise ValueError("Original candidate count differs")
    report = reproject_recording(project, asset, pairs, CAMERAS[name], output, step)
    write(output / f"rank-{rank:02d}.json", report)


def main():
    p = ArgumentParser(description=__doc__)
    for field in ("project", "claim", "output"):
        p.add_argument(field, type=Path)
    a = p.parse_args()
    claim = json.loads(a.claim.read_bytes())
    rank = int(os.environ["SLURM_PROCID"])
    raw = os.environ["SLURM_STEP_ID"]
    if (os.environ["SLURM_JOB_ID"] != claim["parent"] or int(os.environ["SLURM_NTASKS"]) != 2
            or not raw.isdecimal() or not 0 <= rank < 2):
        raise ValueError("The exact zero-DCU Slurm scope is required")
    qualify(a.project, claim, rank, a.output, claim["parent"] + "." + raw)


if __name__ == "__main__":
    main()
