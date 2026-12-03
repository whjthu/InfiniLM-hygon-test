"""Freeze an evaluation-only TUM release and verify the selected VGGT head's input lineage."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile


def digest(file):
    value = sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def document(project, pin):
    path = (project / pin["path"]).resolve(strict=True)
    if not path.is_relative_to(project) or digest(path) != pin["sha256"]:
        raise ValueError("Frozen cohort or lineage document changed")
    return path, json.loads(path.read_bytes())


def exact_terminal(step):
    text = subprocess.check_output(["sacct", "-nP", "-j", step, "-o", "JobIDRaw,State,ExitCode"], text=True, timeout=20)
    if [row for row in text.splitlines() if row.startswith(step + "|")] != [step + "|COMPLETED|0:0"]:
        raise ValueError(f"Expected exact successful accounting for {step}")


def freeze(project, c):
    for step in (c["timestamp_step"], c["data_step"], c["baseline_step"], c["candidate"]["gpu_step"], c["candidate"]["clean_post"]):
        exact_terminal(step)
    specs = {name: document(project, ref) for name, ref in c["lineage"].items()}
    training_path, training = specs["training_bundle"]
    _, earlier = specs["reference_training_bundle"]
    _, authority = specs["head_authority"]
    _, outcome = specs["training_outcome"]
    _, controller = specs["training_controller_result"]
    _, development = specs["development_manifest"]
    if earlier != training or not outcome["passed"] or not controller["comparison"]["comparison_passed"]:
        raise ValueError("Candidate pre-training/tuning lineage differs")
    head = authority["alternate25"]
    if any(head[k] != c["candidate"][k] for k in
           ("gpu_step", "global_step", "file_SHA256", "module_SHA256", "head_bytes_stat", "original_continuous_result_SHA256")):
        raise ValueError("Registered trained head differs")
    if head["original_combined_native_SHA256"] != c["lineage"]["training_controller_result"]["sha256"]:
        raise ValueError("Head was not emitted by the frozen controller result")
    weight = project / c["candidate"]["path"]
    if weight.stat().st_size != head["head_bytes_stat"] or digest(weight) != head["file_SHA256"]:
        raise ValueError("Candidate bytes differ from the original head authority")
    training_ids = {r["sequence"] for r in training["pairs"]}
    development_ids = {r["sequence"] for r in development["windows"]}
    old_media = {entry["SHA256"] for r in development["windows"] for entry in r.get("original_frames", [])}
    for row in training["pairs"]:
        _, pair = document(project, {"path": (training_path.parent / row["manifest"]).relative_to(project).as_posix(),
                                     "sha256": row["manifest_SHA256"]})
        if pair["sequence"] != row["sequence"]:
            raise ValueError("Actual training pair recording differs")
        old_media.update(sha for path, sha in pair["files_SHA256"].items() if path.endswith(".png"))
    references = c["baseline_records"]
    base_path = project / references["path"]
    if digest(base_path) != references["sha256"]:
        raise ValueError("Original baseline predictions changed")
    with base_path.open(encoding="utf-8") as stream:
        baseline = {(r["sequence"], r["frame_ids"][0]): r["inputs_sha256"] for r in map(json.loads, stream)}
    pairs, groups, new_media = [], Counter(), set()
    for report in c["reports"]:
        report_path, data = document(project, report)
        if (data["slurm"] != c["data_step"] or data["sequence"] in training_ids | development_ids
                or data["sequence"] != report["sequence"] or data["passed"] != report["pairs"]):
            raise ValueError("New recording already appeared in a candidate input or failed reprojection")
        for row in data["pairs"]:
            media = set(row["rgb_sha256"] + row["depth_sha256"])
            i = (data["sequence"], row["window"])
            image = report_path.parent / row["rgb_file"]
            if (row["state"] != "REPROJECTION_PASSED" or len(media) != 4 or old_media & media or new_media & media
                    or digest(image) != row["rgb_file_sha256"] or baseline.pop(i, None) != row["rgb_file_sha256"]):
                raise ValueError("Media overlaps, changed, or differs from the frozen baseline")
            new_media.update(media)
            groups[data["sequence"]] += 1
            pairs.append(dict(recording=i[0], pair=i[1], rgb224=image.relative_to(project).as_posix(),
                              rgb224_sha256=row["rgb_file_sha256"], w2c=row["world_to_camera"],
                              original_rgb_sha256=row["rgb_sha256"], original_depth_sha256=row["depth_sha256"]))
    if len(pairs) != 23 or len(groups) != 2 or baseline:
        raise ValueError("Baseline and data version do not cover the same 23 pairs")
    folder = project / "datasets/multimodal-releases" / c["dataset_version"]
    folder.mkdir(mode=0o700)
    manifest = folder / "manifest.jsonl"
    with manifest.open("x", encoding="utf-8", newline="\n") as stream:
        for item in pairs:
            stream.write(json.dumps(item, allow_nan=False, sort_keys=True) + "\n")
    receipt = dict(schema="tum-vggt-fixed-evaluation/v1", version=c["dataset_version"],
                   counts={"train":{"rows":0,"groups":0}, "dev":{"rows":0,"groups":0}, "test":{"rows":23,"groups":2}},
                   rows_by_recording=dict(groups), license="CC BY 4.0", source=c["attribution"],
                   formal_training_authorized=False, scope="evaluation only", manifest_sha256=digest(manifest),
                   source_steps={"time_alignment":c["timestamp_step"],"reprojection":c["data_step"],"baseline":c["baseline_step"]},
                   report_pins=c["reports"], candidate_step=c["candidate"]["gpu_step"],
                   prior_training_recordings=sorted(training_ids), prior_development_recordings=sorted(development_ids),
                   original_media_overlap=0)
    with (folder / "receipt.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")
    handoff = dict(version=c["dataset_version"], manifest_sha256=digest(manifest), evaluation_pairs=23,
                   receipt=(folder / "receipt.json").relative_to(project).as_posix(),
                   receipt_sha256=digest(folder / "receipt.json"), train_recordings=sorted(training_ids),
                   tuning_recordings=sorted(training_ids | development_ids), new_recordings=sorted(groups),
                   original_media_overlap=0)
    control = project / "control/multimodal-data-observation/builds/tum-rgbd-scale.json"
    old = json.loads(control.read_bytes())
    if old["fixed_native_eval"]["slurm"] != c["baseline_step"]:
        raise ValueError("Existing dataset handoff does not match the base evaluation")
    old["evaluation_release"] = handoff
    old["step"]["name"] = f"独立评估版 {c['dataset_version']} · 两段录制、23 对"
    old["step"]["release_id"] = c["dataset_version"]
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=control.parent, delete=False) as stream:
        json.dump(old, stream, ensure_ascii=False, allow_nan=False)
        staged = Path(stream.name)
    try:
        os.replace(staged, control)
    finally:
        staged.unlink(missing_ok=True)
    return handoff


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("claim", type=Path)
    args = p.parse_args()
    print(json.dumps(freeze(args.project.resolve(strict=True), json.loads(args.claim.read_bytes())), ensure_ascii=False))


if __name__ == "__main__":
    main()
