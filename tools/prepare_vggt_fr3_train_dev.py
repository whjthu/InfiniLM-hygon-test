"""Build a recording-separated VGGT training and development manifest from pinned TUM archives."""

from argparse import ArgumentParser
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from audit_vggt_tum_scale_archives import verify
from qualify_tum_scale_reprojection import camera_to_world, inverse_rays, read_depth, reproject, selected_media, write
from tum_vggt_pair import CROP, IMAGE_SIZE, K, intrinsics, read_frame


def prepare(project, asset, output, step):
    audit = verify(project, asset)
    frames = selected_media(project / asset["file"], asset, audit["pairs"])
    k = (K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    distortion = (0,) * 5
    rays = inverse_rays(k, distortion)
    pixels = ((np.arange(IMAGE_SIZE) + .5) * (CROP[2] - CROP[0]) / IMAGE_SIZE).astype(int)
    accepted, rejected = [], []
    for index, pair in enumerate(audit["pairs"], 1):
        depths = [read_depth(frames[row[2]]) for row in pair]
        left, right = [camera_to_world(row[3]) for row in pair]
        forward, reverse = np.linalg.solve(right, left), np.linalg.solve(left, right)
        if not np.allclose(forward @ reverse, np.eye(4), rtol=0, atol=1e-9):
            raise ValueError("Nonreciprocal original camera transformations")
        directions = [reproject(depths[0], depths[1], forward, rays, k, distortion),
                      reproject(depths[1], depths[0], reverse, rays, k, distortion)]
        window_tag = f'-w{asset["windows"]}' if "windows" in asset else ""
        label = f'{asset["sequence"]}{window_tag}-{index:02d}'
        row = dict(id=label, recording=asset["sequence"], split=asset["split"], archive_sha256=asset["sha256"],
                   original_rgb_sha256=[sha256(frames[x[1]]).hexdigest() for x in pair],
                   original_depth_sha256=[sha256(frames[x[2]]).hexdigest() for x in pair], reprojection=directions)
        if not all(value["passed"] for value in directions):
            rejected.append(row)
            continue
        images = np.stack([read_frame(frames[x[1]], "rgb") for x in pair])
        depth224 = np.stack([value[np.ix_(pixels + CROP[1], pixels + CROP[0])] for value in depths]).astype(np.float32)
        path = output / f"{label}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, images=images, depths=depth224, point_masks=depth224 > 0,
                                intrinsics=np.repeat(intrinsics()[None], 2, axis=0).astype(np.float32),
                                extrinsics=np.stack((np.eye(4)[:3], forward[:3])).astype(np.float32))
        rgb = io.BytesIO()
        np.save(rgb, images, allow_pickle=False)
        row.update(file=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                   rgb224_sha256=sha256(rgb.getvalue()).hexdigest())
        accepted.append(row)
    return dict(slurm=step, recording=asset["sequence"], split=asset["split"], planned=audit["accepted_pairs"],
                accepted=accepted, rejected=rejected)


def picture_hashes(row, field):
    values = row[field]
    return {values} if isinstance(values, str) else set(values)


def dense_training_audit(project, prior_binding, current_rows):
    prior_bytes = (project / prior_binding["manifest"]).read_bytes()
    if sha256(prior_bytes).hexdigest() != prior_binding["sha256"]:
        raise ValueError("Prior TUM training manifest differs")
    prior_rows = [json.loads(line) for line in prior_bytes.splitlines()]
    prior_frames = {field: set().union(*(picture_hashes(row, field) for row in prior_rows))
                    for field in ("original_rgb_sha256", "original_depth_sha256")}
    new_rows = sum(all(not (picture_hashes(row, field) & hashes) for field, hashes in prior_frames.items())
                   for row in current_rows)
    if new_rows < prior_binding["min_fully_new_training_pairs"]:
        raise ValueError(f"Only {new_rows} training pairs use entirely new RGB and depth frames")
    return dict(prior_manifest_sha256=prior_binding["sha256"], prior_rows=len(prior_rows),
                fully_new_training_pairs=new_rows, prior_frame_overlap_pairs=len(current_rows) - new_rows)


def publish(project, claim, output, step):
    holdout = (project / claim["holdout_manifest"]).read_bytes()
    if sha256(holdout).hexdigest() != claim["holdout_sha256"]:
        raise ValueError("Locked TUM evaluation manifest differs")
    locked = [json.loads(line) for line in holdout.splitlines()]
    reports = [json.loads((output / f"rank-{rank:02d}.json").read_bytes()) for rank in range(len(claim["recordings"]))]
    data = {"train": [], "development": []}
    for asset, report in zip(claim["recordings"], reports, strict=True):
        if (report["slurm"], report["recording"], report["split"]) != (step, asset["sequence"], asset["split"]):
            raise ValueError("Slurm or recording binding differs")
        rows = report["accepted"]
        if len(rows) < asset.get("min_accepted", 1) or len(rows) + len(report["rejected"]) != report["planned"]:
            raise ValueError(f'No fully accounted qualified input for {asset["sequence"]}')
        data[asset["split"]].extend(rows)
    if len(locked) != 23 or any(not rows for rows in data.values()):
        raise ValueError("Expected frozen 23-pair holdout and two nonempty output splits")
    groups = [*data.values(), locked]
    fields = ("recording", "original_rgb_sha256", "original_depth_sha256", "rgb224_sha256")
    for field in fields:
        seen = set()
        for rows in groups:
            identities = set().union(*(picture_hashes(row, field) for row in rows))
            if seen & identities:
                raise ValueError(f"Cross-split {field} overlap")
            seen.update(identities)
    prior_binding = claim.get("prior_training_release")
    dense_audit = dense_training_audit(project, prior_binding, data["train"]) if prior_binding else None
    listing = b"".join(json.dumps(row, allow_nan=False, sort_keys=True).encode() + b"\n"
                       for rows in data.values() for row in rows)
    with (output / "manifest.jsonl").open("xb") as stream:
        stream.write(listing)
    receipt = dict(slurm=step, manifest_sha256=sha256(listing).hexdigest(), holdout_sha256=claim["holdout_sha256"],
                   counts={split: len(rows) for split, rows in data.items()}, holdout_pairs=len(locked),
                   overlap_fields=fields, recordings=[{k: r[k] for k in ("recording", "split", "planned")}
                               | {"accepted": len(r["accepted"]), "rejected": len(r["rejected"])} for r in reports],
                   license=claim["license"], model_updates=0)
    if dense_audit is not None:
        receipt["dense_training_audit"] = dense_audit
    write(output / "receipt.json", receipt)
    print(json.dumps(receipt, allow_nan=False))


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ("project", "claim", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    claim = json.loads(args.claim.read_bytes())
    rank = int(os.environ["SLURM_PROCID"])
    step = os.environ["SLURM_STEP_ID"]
    if (os.environ["SLURM_JOB_ID"] != claim["parent"] or not step.isdecimal()
            or int(os.environ["SLURM_NTASKS"]) != len(claim["recordings"]) or not 0 <= rank < len(claim["recordings"])):
        raise ValueError("Unexpected Slurm allocation for archive verification")
    step = f'{claim["parent"]}.{step}'
    report = prepare(args.project, claim["recordings"][rank], args.output, step)
    rank_file = args.output / f"rank-{rank:02d}.json"
    pending = rank_file.with_suffix(".part")
    write(pending, report)
    pending.rename(rank_file)
    if rank == 0:
        deadline = monotonic() + 120
        while not all((args.output / f"rank-{i:02d}.json").is_file() for i in range(1, len(claim["recordings"]))):
            if monotonic() >= deadline:
                raise TimeoutError("Peer archive receipts did not arrive")
            sleep(1)
        publish(args.project, claim, args.output, step)


if __name__ == "__main__":
    main()
