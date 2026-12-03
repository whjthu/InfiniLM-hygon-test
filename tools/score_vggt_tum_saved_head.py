"""Score the unchanged saved TUM camera head against the sealed VGGT basis."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from score_vggt_tum_reprojected import checksum, inputs, runtime


def pinned_state(torch, path, bytes_expected, expected):
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        hasher = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
        if info.st_size != bytes_expected or hasher.hexdigest() != expected:
            raise ValueError("Original weights or original trained head changed")
        stream.seek(0)
        data = torch.load(stream, map_location="cpu", weights_only=True)
        after = os.fstat(stream.fileno())
        if (after.st_size, after.st_mtime_ns) != (info.st_size, info.st_mtime_ns):
            raise ValueError("Weights changed while being read")
    return data


def frozen_cohort(project, home, c):
    binding = json.loads((home / "release-binding.json").read_bytes())
    receipt = project / binding["receipt"]
    manifest = receipt.parent / "manifest.jsonl"
    if (binding["version"] != c["dataset_version"] or checksum(receipt) != binding["receipt_sha256"]
            or checksum(manifest) != binding["manifest_sha256"] or binding["original_media_overlap"] != 0):
        raise ValueError("Qualified evaluation version has changed")
    cases = inputs(project, c)
    baseline = project / c["baseline_records"]["path"]
    if checksum(baseline) != c["baseline_records"]["sha256"]:
        raise ValueError("Frozen base predictions changed")
    with baseline.open(encoding="utf-8") as file:
        prior = {(p["sequence"], p["frame_ids"][0]): p for p in map(json.loads, file)}
    with manifest.open(encoding="utf-8") as file:
        expected = {(r["recording"], r["pair"]): r["rgb224_sha256"] for r in map(json.loads, file)}
    current = {(group, i): image_sha for group, i, _, _, image_sha in cases}
    if (len(cases) != 23 or expected != current or current != {k: r["inputs_sha256"] for k, r in prior.items()}):
        raise ValueError("Paired inputs differ from the original baseline or evaluation version")
    return cases, prior, binding


def evaluate(project, home, c, out):
    cases, prior, binding = frozen_cohort(project, home, c)
    torch, module_sha, autocast, sync, model_type, decode = runtime(project, c)
    step = os.environ["SLURM_STEP_ID"]
    if not step.isdecimal() or os.environ["SLURM_JOB_ID"] != c["parent"] or torch.cuda.device_count() != 1:
        raise ValueError("Expected one DCU in the claimed Slurm parent")
    scorer_path = home / c["scorer"]
    if checksum(scorer_path) != c["scorer_sha256"]:
        raise ValueError("Canonical directed-pose scorer changed")
    scorer = {"__name__": "vg_tum_saved_head"}
    exec(compile(scorer_path.read_bytes(), str(scorer_path), "exec"), scorer)
    base = pinned_state(torch, project / c["weights"], c["weight_bytes"], c["weight_sha256"])
    model = model_type(enable_camera=True, enable_point=False, enable_depth=False, enable_track=False)
    missing, extra = model.load_state_dict(base.get("model", base), strict=False)
    del base
    if missing or any(not key.startswith(("point_head.", "depth_head.", "track_head.")) for key in extra):
        raise ValueError("Native original camera-only model cannot load the base")
    if module_sha(model.camera_head) != scorer["BASE_HEAD"] or module_sha(model.aggregator) != scorer["AGGREGATOR"]:
        raise ValueError("Base head or aggregator changed")
    head = c["candidate"]
    restored = pinned_state(torch, project / head["path"], head["head_bytes_stat"], head["file_SHA256"])
    if "checkpoint_head_key" in head:
        if (restored.get("global_step") != head["global_step"]
                or restored.get("manifest_sha256") != head["training_manifest_sha256"]):
            raise ValueError("Saved optimizer step or training dataset differs")
        restored = restored[head["checkpoint_head_key"]]
    model.camera_head.load_state_dict(restored, strict=True)
    del restored
    if module_sha(model.camera_head) != head["module_SHA256"]:
        raise ValueError("Adapted camera head does not match the original training release")
    model.eval().requires_grad_(False).cuda()
    rows = []
    progress = out / "records.jsonl"
    with progress.open("x", encoding="utf-8", newline="\n") as file:
        for group, i, images, truth, checksum_rgb in cases:
            tensor = torch.from_numpy(images.astype(np.float32)).permute(0, 3, 1, 2).div(255).unsqueeze(0).cuda()
            sync()
            started = perf_counter()
            with torch.inference_mode(), autocast():
                pose = model(tensor)["pose_enc"]
            sync()
            elapsed = perf_counter() - started
            error = {"pair_error_deg": None}
            if tuple(pose.shape) == (1, 2, 9) and pose.is_cuda and torch.isfinite(pose).all():
                extrinsics, _ = decode(pose.float(), (224, 224), build_intrinsics=False)
                prediction = extrinsics[0].cpu().numpy()
                if np.isfinite(prediction).all():
                    error = scorer["angular_errors"](prediction, truth)
            record = dict(sequence=group, frame_ids=[i], baseline=prior[(group, i)]["baseline"], updated=error,
                          inputs_sha256=checksum_rgb, forward_seconds=elapsed)
            rows.append(record)
            print(json.dumps(record, allow_nan=False), file=file, flush=True)
    if module_sha(model.camera_head) != head["module_SHA256"] or module_sha(model.aggregator) != scorer["AGGREGATOR"]:
        raise ValueError("Evaluation altered the saved model state")
    score = scorer["summarize_development"]
    with (out / "result.json").open("x", encoding="utf-8", newline="\n") as file:
        json.dump(dict(slurm=c["parent"] + "." + step, candidate_step=head["gpu_step"], optimizer_updates=0,
                       baseline_step=c["baseline_step"], dataset_version=c["dataset_version"],
                       dataset_receipt_sha256=binding["receipt_sha256"], input_pairs=len(rows), all=score(rows),
                       by_recording={g: score([v for v in rows if v["sequence"] == g])
                                     for g in sorted({v["sequence"] for v in rows})},
                       records_sha256=checksum(progress)), file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("probe", "evaluate"))
    for key in ("project", "home", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    c = json.loads((a.home / "claim.json").read_bytes())
    if a.action == "probe":
        cases, _, _ = frozen_cohort(a.project, a.home, c)
        runtime(a.project, c)
        print(f"VGGT_TUM_PAIRED_READY {len(cases)}")
    else:
        evaluate(a.project, a.home, c, a.output)


if __name__ == "__main__":
    main()
