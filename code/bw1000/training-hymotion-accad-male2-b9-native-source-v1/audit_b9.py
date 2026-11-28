"""Read-only first-128 geometry and marker-heading diagnostic for ACCAD Male2 B9."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import struct
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ROOT_EVIDENCE = "6443a807bf67cce628101c7d7c1c1c1e0fae3b12083087c85d31b6315433dc13"
LABEL_EVIDENCE = "4b917a3635240b87c4dcbae827688eb547a03f7114267c09c741dbd8087c2e7e"
SOURCE_NAMES = {
    "tools/audit_hymotion_accad_source_fk.py": "7dc34a8a444510d28e8438061b4ba19048af7f529f770207a5a4602590e427ed",
    "tools/build_hymotion_accad_wooden_pilot.py": "34f37cf16abafa204bd9f53b5c76864f27dd725d7074617d0edb0debde48da66",
    "tools/audit_hymotion_accad_skeletons.py": "76a1c11713a809542bc461c2e3e2b460c1bf58bc076069d984e5a4dffc982420",
    "tools/check_hymotion_accad_lower_leg_phase.py": "7932dbd82b4961fde5cf5fb94c633a58788822d29561fa6e85d2292a7633c6ca",
    "tools/audit_hymotion_accad_cohort_scale.py": "0156c178c063d1649225a1ba9267ea654c75c6e29bd11cdc623e9d4c69e7516f",
    "tools/audit_hymotion_accad_quickwalk_scale.py": "c103b9d8368cab7c3e1f7913de56a234278a8fd567e14fa210eb9f2eaff5d01e",
    "tools/verify_hymotion_publisher_feature_assets.py": "d9dd9bc726d05e03fad4e5006c9437f43de5141466baf564f9cf8f1cfc7b1e2b",
    "local-only/hymotion-accad-male1-b03-label-witness-v1/check_labels.py": "24ab43cf8f32bc5fe4bdcce8ced2d6e8eaf4a899a5b19d30db8741398a0cd875",
}
BVH = ("Male2_bvh.zip", 7242625, "f30dc56f8557d4b9f1bd6b8b0c4218c076471de0a9c1a20f3bc4a8b776cc14b1")
PARTITION = "development"
NAMES = {
    "pelvis_lateral": (("male2:RFWT", "male2:RBWT"), ("male2:LFWT", "male2:LBWT")),
    "pelvis_forward": (("male2:LBWT", "male2:RBWT"), ("male2:LFWT", "male2:RFWT")),
    "left_foot": (("male2:LHEE",), ("male2:LTOE",)),
    "right_foot": (("male2:RHEE",), ("male2:RTOE",)),
}
SOURCE_BVH = "Male2_B9_WalkTurnLeft90.bvh"
SOURCE_C3D = "B9 -  Walk turn left 90.c3d"
CALIBRATION = "male2 Calibration.c3d"
PRIVATE = REPO / "local-only"


def digest(raw):
    return sha256(raw).hexdigest()


def need(ok, gate):
    if not ok:
        raise ValueError(gate)


def read_pinned(path, sha, size=None):
    with path.open("rb") as file:
        raw = file.read((size if size is not None else 128 << 10) + 1)
    need(digest(raw) == sha and (size is None or len(raw) == size), "EXACT_ORIGINAL_SOURCE_OR_RECEIPT")
    return raw


def member(folder, archive, pin, fn):
    with fn(folder / archive[0], archive[1], archive[2]) as source:
        info = [item for item in source.infolist() if item.filename == pin["name"]]
        need(len(info) == 1 and info[0].file_size == pin["bytes"], "EXACT_SINGLE_ARCHIVE_MEMBER")
        with source.open(info[0]) as file:
            raw = file.read(pin["bytes"] + 1)
    need(len(raw) == pin["bytes"] and digest(raw) == pin["SHA256"], "EXACT_C3D_OR_BVH_MEMBER_BODY")
    return raw


def named_records(raw, names, desired, expected_frames):
    need(len(desired) == len(set(desired)) == 41 and
         all(name.startswith("male2:") and name in names for name in desired), "EXACT_41_NAMESPACED_MARKERS")
    points, analog, start, end = struct.unpack_from("<HHHH", raw, 2)
    block = struct.unpack_from("<H", raw, 16)[0]
    vax = lambda at: struct.unpack("<f", raw[at+2:at+4] + raw[at:at+2])[0] / 4
    scale, rate = vax(12), vax(20)
    frames = end - start + 1
    need(points == len(names) and analog == 0 and rate == 120 and 0 < scale < 1 and frames == expected_frames,
         "EXACT_SIGNED_DEC_120_HZ_C3D")
    offset = (block - 1) * 512
    need(0 < offset < len(raw) and offset + frames * points * 8 <= len(raw), "BOUNDED_C3D_POINT_STORAGE")
    storage = np.frombuffer(raw, dtype="<i2", count=frames * points * 4, offset=offset).reshape(frames, points, 4)
    records = storage[:, [names.index(name) for name in desired]]
    return records[..., :3].astype("float64") * scale, records[..., 3] >= 0


def marker_vectors(values, valid, desired):
    output = {}
    for label, (base, end) in NAMES.items():
        i = [desired.index(name) for name in base]
        j = [desired.index(name) for name in end]
        output[label] = (values[:, j].mean(axis=1) - values[:, i].mean(axis=1),
                         valid[:, i+j].all(axis=1))
    return output


def angles(vectors):
    horiz = np.linalg.norm(vectors[:, :2], axis=1)
    valid = (horiz > 1e-7) & (horiz > .2 * np.linalg.norm(vectors, axis=1))
    return np.arctan2(vectors[:, 1], vectors[:, 0]), valid


def heading(physical, candidate, marker_valid):
    marker, marker_projection = angles(physical)
    model, model_projection = angles(candidate)
    valid = marker_valid & marker_projection & model_projection
    fit, hold = valid.copy(), valid.copy()
    fit[64:] = False
    hold[:64] = False
    if not fit.any() or not hold.any():
        return dict(fit_valid=int(fit.sum()), holdout_valid=int(hold.sum()), measured=False)
    relative = np.exp(1j * (marker - model))
    center = relative[fit].mean()
    if abs(center) < 1e-8:
        return dict(fit_valid=int(fit.sum()), holdout_valid=int(hold.sum()), measured=False)
    heldout = np.degrees(np.angle(relative[hold] * np.conj(center)))
    pair = valid[:-1] & valid[1:]
    pair[:64] = False
    marker_change = np.degrees(np.angle(np.exp(1j * np.diff(marker))))[pair]
    model_change = np.degrees(np.angle(np.exp(1j * np.diff(model))))[pair]
    return dict(fit_valid=int(fit.sum()), holdout_valid=int(hold.sum()), measured=True,
                first_half_only_constant_yaw_deg=float(np.degrees(np.angle(center))),
                fit_circular_coherence=float(abs(center)), holdout_rms_deg=float(np.sqrt(np.mean(heldout**2))),
                holdout_median_abs_deg=float(np.median(abs(heldout))), holdout_signed_change_intervals=int(pair.sum()),
                holdout_total_marker_turn_deg=float(marker_change.sum()), holdout_total_model_turn_deg=float(model_change.sum()))


def report_headings(measured, source, target, so, to, axes, signs, align):
    def project(value, transformed):
        if transformed:
            value = value @ align
        return value[:, axes] * signs

    def vectors(coords, mapping, transformed=False):
        def difference(end, start):
            return project(coords[:, mapping.index(end)] - coords[:, mapping.index(start)], transformed)
        if transformed:
            hip = difference("L_Hip", "R_Hip")
            up = difference("Spine1", "Pelvis")
            feet = dict(left_foot=difference("L_Foot", "L_Ankle"), right_foot=difference("R_Foot", "R_Ankle"))
        else:
            hip = difference("LeftUpLeg", "RightUpLeg")
            up = difference("ToSpine", "Hips")
            feet = dict(left_foot=difference("LeftToeBase", "LeftFoot"), right_foot=difference("RightToeBase", "RightFoot"))
        forward = np.cross(hip, up)
        return dict(pelvis_lateral=hip, pelvis_forward=forward, **feet)

    output = {}
    for label, vector in (("source_BVH", vectors(source, so)), ("target_Wooden", vectors(target, to, True))):
        probes = {}
        for name, (points, validity) in measured.items():
            same = heading(points, vector[name], validity)
            reflected = heading(points, vector[name] * [1, -1, 1], validity)
            other = {"left_foot": "right_foot", "right_foot": "left_foot"}.get(name)
            control = heading(points, vector[other], validity) if other else None
            probes[name] = dict(same= same, reversed_yaw_control=reflected, swapped_side_control=control)
        output[label] = probes
    return output


def evaluate(args):
    for relative, pin in SOURCE_NAMES.items():
        read_pinned(REPO / relative, pin)
    sys.path.insert(0, str(REPO / "tools"))
    from audit_hymotion_accad_cohort_scale import read_archive
    from audit_hymotion_accad_quickwalk_scale import public_c3d_units
    from audit_hymotion_accad_skeletons import SELECTION_SHA, WOODEN_TO_BVH, inspect_mapping, inspect_wooden
    from audit_hymotion_accad_source_fk import pose_summary, read_source_frames, source_matrices
    from build_hymotion_accad_wooden_pilot import build_frames, rest_basis, yaw_to_positive_z
    from check_hymotion_accad_lower_leg_phase import source_positions
    from verify_hymotion_publisher_feature_assets import load_geometry

    refs = REPO / "results/bw1000/2026-11-28"
    root = json.loads(read_pinned(refs / "specialized-hymotion-accad-male2-b9-first-independent-root-geometry-and-calibration-roster.json", ROOT_EVIDENCE))
    labels_proof = json.loads(read_pinned(refs / "specialized-hymotion-b9-calibration-41-live-namespaced-tracks.json", LABEL_EVIDENCE))
    align_proof = root["actual_root_geometry"]
    need(root["only_aligned_pair"] == dict(c3d=SOURCE_C3D, bvh=SOURCE_BVH)
         and align_proof["root_alignment_pass"] is True and align_proof["holdout_used_for_selection"] is False
         and align_proof["fit_valid"] == align_proof["holdout_valid"] == 64
         and align_proof["strict_holdout_rms_mm_gate"] == 40 and align_proof["holdout_rms_mm"] < 40,
         "ORIGINAL_B9_ROOT_AND_SPLIT_ADMISSION")
    selected = json.loads(read_pinned(args.bvh / "locomotion-selected-85.private.json", SELECTION_SHA))["records"]
    row, = (item for item in selected if item["member"] == SOURCE_BVH)
    need(row["split"] == PARTITION and row["archive"] == BVH[0], "PRESERVE_ORIGINAL_DEVELOPMENT_PARTITION")
    bvh = member(args.bvh, BVH, dict(row, name=row["member"]), read_archive)
    capture = {item["name"]: item for item in root["exact_c3d_assets"]}
    archives = {item["name"]: (item["name"], item["bytes"], item["SHA256"]) for item in root["archives"]}
    walk = member(args.c3d, archives["Male2Walking_c3d.zip"], capture[SOURCE_C3D], read_archive)
    stand = member(args.c3d, archives["Male2General_c3d.zip"], capture[CALIBRATION], read_archive)

    label_source = REPO / next(name for name in SOURCE_NAMES if name.endswith("check_labels.py"))
    labels = runpy.run_path(str(label_source))["point_labels"]
    walk_names, _ = labels(walk, public_c3d_units)
    stand_names, _ = labels(stand, public_c3d_units)
    selected_names = [name for name in stand_names if name.startswith("male2:")]
    original_labels = labels_proof["observation"]
    label_digest = lambda items: digest(json.dumps(items, separators=(",", ":")).encode())
    need(original_labels["exact_full_name_overlap"] == 41 and selected_names == walk_names
         and [label_digest(items) for items in (walk_names, stand_names)] ==
         [item["labels_SHA256"] for item in original_labels["tables"]], "EXACT_FROZEN_FULL_NAME_ROSTER_ONLY")
    coords, valid = named_records(walk, walk_names, selected_names, 604)
    neutral, neutral_valid = named_records(stand, stand_names, selected_names, 360)
    window = align_proof["lag_C3D_frames"] + np.arange(128) * 4
    axes, signs = align_proof["axis_source"], np.asarray(align_proof["axis_signs"])
    need(axes == [0, 2, 1] and signs.tolist() == [-1, 1, 1] and window[0] == 0 and window[-1] == 508,
         "EXACT_ORIGINAL_B9_SYNC_AND_PROPER_AXES")
    measured = marker_vectors(coords[window], valid[window], selected_names)
    neutral_vectors = marker_vectors(neutral, neutral_valid, selected_names)

    joints, frames = read_source_frames(BytesIO(bvh), row)
    source = pose_summary(joints, frames)
    target = inspect_wooden(args.wooden)["target_joints"]
    mapping = inspect_mapping(joints, target)
    report = dict(partition=PARTITION, BVH_SHA256=row["SHA256"], C3D_SHA256=capture[SOURCE_C3D]["SHA256"],
                  calibration_SHA256=capture[CALIBRATION]["SHA256"], source_fk=source,
                  mapping_status=mapping["status"], sync=dict(fit=64, holdout=64, fps=30, c3d_rate=120,
                  axis_source=axes, axis_signs=signs.tolist(), lag_frames=0,
                  root_holdout_rms_mm=align_proof["holdout_rms_mm"], strict_root_gate_mm=40),
                  named_tracks_used=41, bare_tracks_used=0, native_source_cache_rows=0, training_READY=False)
    if mapping["status"] != "NAME_AND_PARENT_GRAPH_MATCH":
        return report
    indices = mapping["bvh_joint_indices_in_wooden_order"]
    need(len(indices) == len(set(indices)) == 22 and all(
        joints[i]["name"] == WOODEN_TO_BVH[joint["name"]] for i, joint in zip(indices, target, strict=True)),
        "EXACT_22_SEMANTIC_AND_BILATERAL_GRAPH")
    geometry = load_geometry(args.wooden)
    raw, _, geometry_report = build_frames(joints, frames, geometry, indices)
    offsets = np.asarray([joints[i]["offset"] for i in indices])
    nodes, parents = geometry[4][:22], geometry[5][:22]
    corrections, _ = rest_basis(offsets, nodes - nodes[parents], parents)
    align = yaw_to_positive_z((source_matrices(frames[0, 3:6]) @ corrections[0])[:, 2])
    report.update(wooden22_in_memory_geometry=geometry_report, source_to_target_right_handed=
                  bool(np.linalg.det(align) > 0 and (np.linalg.det(corrections) > 0).all()))
    torso, torso_valid = neutral_vectors["pelvis_lateral"]
    front, front_valid = neutral_vectors["pelvis_forward"]
    orientation = np.cross(torso, front)
    observed = torso_valid & front_valid
    report["calibration_physical_pelvis"] = dict(valid_frames=int(observed.sum()),
        normal_positive_vertical_frames=int((orientation[observed, 2] > 0).sum()),
        normal_negative_vertical_frames=int((orientation[observed, 2] < 0).sum()))
    names, positions = source_positions(joints, frames)
    headings = report_headings(measured, positions, raw[:, 135:].reshape(128, 22, 3),
                               names, [joint["name"] for joint in target], axes, signs, align)
    report["paired_marker_heading"] = headings
    report["native_arrays_written"] = 0
    report["formal_domain_credit"] = 0
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("bvh", "c3d", "wooden", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    scope = args.output.parent.resolve(strict=True)
    need(scope.is_relative_to(PRIVATE.resolve(strict=True)) and not args.output.exists(), "FRESH_PRIVATE_RESULT_ONLY")
    doc = evaluate(args)
    raw = (json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with args.output.open("xb") as file:
        file.write(raw)
    print(json.dumps(dict(mapping=doc["mapping_status"], result_SHA256=digest(raw),
                          native_source_cache_rows=doc["native_source_cache_rows"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
