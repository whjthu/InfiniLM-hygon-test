"""Compare two frozen Female1 B10 conversions with independent chest markers."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct

import numpy as np

from audit_hymotion_accad_cohort_scale import COHORTS, read_archive
from audit_hymotion_accad_quickwalk_scale import public_c3d_units
from build_hymotion_accad_wooden_pilot import COHORT_CALIBRATION_SHA, normalize_rows, world_rotations


OLD = "a307d5748b08bf75f9be719688dc26ab48f4c2bd2c9f73948dbedbb0abe29a8d"
NEUTRAL = "f3b4859f95bfce119bffb6af0f9f8eaf2c0e4d26c09b61fdfb3d2f3396332e2f"
NAMES = "f29139c07a3e8c160cb3512428aac6e272697ade096a7e682024c47424e064d1"
PARENTS = "98a20fa3b53193790b63d9ac3a9c917f2f70fbe6e053dca495c75317ff4b756a"
C3D = "d31901d87a1b37c7cd71f483304af60ae52cac03e115617b2e3af4e7dff0a6dd"
MARKERS = ("Female1:C7", "Female1:T10", "Female1:CLAV", "Female1:STRN")


def pinned(path, pin, cap):
    with path.open("rb") as stream:
        raw = stream.read(cap + 1)
    if not 0 < len(raw) <= cap or sha256(raw).hexdigest() != pin:
        raise ValueError(f"Frozen source differs for {path.name}")
    return raw


def marker_forward(raw, first_aligned_sample):
    points, analog, first, last = struct.unpack_from("<HHHH", raw, 2)
    block = struct.unpack_from("<H", raw, 16)[0]
    scale = struct.unpack("<f", raw[14:16] + raw[12:14])[0] / 4
    rate = struct.unpack("<f", raw[22:24] + raw[20:22])[0] / 4
    if (points, analog, rate) != (41, 0, 120) or not 0 < scale < 1 or public_c3d_units(raw) != "mm":
        raise ValueError("Expected the 120 Hz integer ACCAD capture")

    section = (raw[0] - 1) * 512
    end = section + raw[section + 2] * 512
    pos, point_group, labels_by_group = section + 4, None, {}
    while pos + 4 <= end:
        length, group = struct.unpack_from("bb", raw, pos)
        if not length or not group:
            break
        at = pos + 2 + abs(length)
        offset = struct.unpack_from("<H", raw, at)[0]
        if offset < 3 or at + offset > end:
            raise ValueError("Malformed C3D parameter extent")
        field = raw[pos + 2:at]
        if field == b"POINT" and group < 0:
            point_group = -group
        if field == b"LABELS" and group > 0:
            labels_by_group[group] = raw[at + 2:at + offset]
        pos = at + offset
    labels = labels_by_group[point_group]
    width, count = labels[2:4]
    if labels[:2] != b"\xff\x02" or count != points or len(labels) < 4 + width * count:
        raise ValueError("Malformed C3D labels")
    names = [labels[i:i + width].decode("ascii").strip() for i in range(4, 4 + width * count, width)]
    if len(set(names)) != points or any(name not in names for name in MARKERS):
        raise ValueError("An exact female chest marker is missing or ambiguous")

    samples = last - first + 1
    indexes = first_aligned_sample + 4 * np.arange(128)
    if indexes[0] < 0 or indexes[-1] >= samples:
        raise ValueError("The measured capture does not cover all frozen frame times")
    coords = np.frombuffer(raw, dtype="<i2", count=samples * points * 4,
                           offset=(block - 1) * 512).reshape(samples, points, 4)
    selected = coords[indexes][:, [names.index(name) for name in MARKERS]]
    xyz = selected[..., :3].astype("f8") * scale / 1000
    front = xyz[:, 2:].mean(axis=1) - xyz[:, :2].mean(axis=1)
    return front, (selected[..., 3] >= 0).all(axis=1)


def vectors(raw, parents, joint):
    if raw.shape != (128, 201) or raw.dtype != np.float32 or not np.isfinite(raw).all():
        raise ValueError("Unexpected native motion layout")
    col = raw[:, 3:135].astype("f8").reshape(128, 22, 3, 2)
    x = normalize_rows(col[..., 0])
    y = normalize_rows(col[..., 1] - (col[..., 1] * x).sum(axis=-1, keepdims=True) * x)
    z = np.cross(x, y)
    worlds = world_rotations(np.stack((x, y, z), axis=-1), parents)
    return worlds[:, joint, [0, 2], 2]


def heldout_heading(physical, model, valid):
    # The only fitted term is a constant yaw. Fit it on the first half only.
    phase = np.angle((physical[:, 0] + 1j * physical[:, 1]) *
                     (model[:, 0] - 1j * model[:, 1]))
    fit, test = valid[:64], valid[64:]
    if min(fit.sum(), test.sum()) < 40:
        raise ValueError("Too few same-frame marker observations to estimate own heading")
    offset = np.angle(np.exp(1j * phase[:64][fit]).mean())
    residual = np.degrees(np.angle(np.exp(1j * (phase[64:][test] - offset))))
    return {"fit_frames": int(fit.sum()), "heldout_frames": int(test.sum()),
            "fitted_constant_yaw_deg": float(np.degrees(offset)),
            "heldout_RMS_deg": float(np.sqrt(np.mean(residual ** 2))),
            "heldout_p95_abs_deg": float(np.quantile(np.abs(residual), .95))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    assets = args.root / "wooden-publisher-76957e3"
    cohort = args.root / "cohort-calibration-walking-c3d"
    calibration = json.loads(pinned(cohort / "calibration-B10-B11-original-first.json", COHORT_CALIBRATION_SHA,
                                    128 << 10))["results"]["Female1"]["pairs"]["10"]
    size, pin, names = COHORTS["Female1"]
    with read_archive(cohort / "Female1Walking_c3d.zip", size, pin) as archive:
        raw = archive.read(names[10])
    if sha256(raw).hexdigest() != C3D or calibration["C3D_member_SHA256"] != C3D:
        raise ValueError("Wrong physical B10 capture")
    front, marker_valid = marker_forward(raw, calibration["start_offset_C3D_frames"])
    physical = (front[:, calibration["axes"]] * calibration["signs"])[:, [0, 2]]
    names = json.loads(pinned(assets / "joint_names.json", NAMES, 4096))
    parents = np.frombuffer(pinned(assets / "kintree.bin", PARENTS, 208), dtype="<i4")[:22]
    joint = names.index("Spine3")
    if joint != (57 - 3) // 6 or int(parents[joint]) != names.index("Spine2"):
        raise ValueError("Expected frozen Wooden local rotation layout")

    models, peaks = {}, {}
    for tag, folder, pin in (("original", "three-B10-wooden-CPU-geometry-v2-first", OLD),
                             ("neutral", "three-B10-wooden-neutral-pilot-first", NEUTRAL)):
        clip = pinned(args.root / folder / "geometry-candidate.private.npz", pin, 1 << 20)
        with np.load(BytesIO(clip), allow_pickle=False) as store:
            models[tag] = vectors(store["Female1_raw"], parents, joint)
            local_zx = store["Female1_normalized"][:, 57]
            peaks[tag] = {"column57_peak": float(np.abs(local_zx).max()),
                          "column57_over8": int((np.abs(local_zx) > 8).sum())}

    same_frames = (marker_valid & (np.linalg.norm(physical, axis=1) > .05)
                   & (np.linalg.norm(models["original"], axis=1) > .20)
                   & (np.linalg.norm(models["neutral"], axis=1) > .20))
    headings = {tag: heldout_heading(physical, model, same_frames) for tag, model in models.items()}
    reflected = {tag: heldout_heading(physical, model * (1, -1), same_frames) for tag, model in models.items()}
    print(json.dumps({"capture_SHA256": C3D, "original_SHA256": OLD, "neutral_SHA256": NEUTRAL,
                      "training_partition": "Female1", "marker_count": len(MARKERS), "joint": "Spine3",
                      "heading": headings, "reflected_yaw_controls": reflected, "normalization": peaks,
                      "valid_common_frames": int(same_frames.sum()), "planned_frames": 128,
                      "training_rows_added": 0, "GPU_steps": 0}, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
