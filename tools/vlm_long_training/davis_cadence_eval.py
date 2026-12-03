"""Consume paired dense/sparse DAVIS clips and score only the original final frame."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from statistics import mean
import subprocess

from audio_release_preflight import pinned, rows, under
from textocr_score import read_index


POSITIONS = {"dense": (0, 1, 2, 3, 4, 5), "sparse": (0, 3, 5)}


def read_plan(project, spec, scope):
    root = under(project, Path(spec["release"]))
    receipt = json.loads(pinned(root / "receipt.json", spec["receipt_sha256"]).read_bytes())
    if not receipt["evaluation_only"] or receipt["counts"]["test"] != {"rows": 75, "groups": 7, "source_frames": 450}:
        raise ValueError("Unexpected DAVIS paired release")
    def member(name):
        return pinned(root / name, receipt["outputs"][name]["sha256"])
    arms = {arm: read_index(member(arm + ".jsonl")) for arm in POSITIONS}
    dense, sparse = arms["dense"], arms["sparse"]
    if dense.keys() != sparse.keys() or len(dense) != 75:
        raise ValueError("Paired DAVIS clip IDs differ")
    groups = Counter()
    all_frames = set()
    for key, base in dense.items():
        other = sparse[key]
        if any(base[field] != other[field] for field in ("sequence", "first_frame_mask", "target_frame_id", "task")):
            raise ValueError("Cadence changed the first-frame annotation or the last target")
        frames, ids = base["frames"], base["original_frame_ids"]
        if (len(frames) != 6 or len(set(ids)) != 6 or other["frames"] != [frames[i] for i in POSITIONS["sparse"]]
                or other["original_frame_ids"] != [ids[i] for i in POSITIONS["sparse"]] or ids[-1] != base["target_frame_id"]):
            raise ValueError("Sparse arm is not the locked subset of the dense original clip")
        for path in {*frames, base["first_frame_mask"]}:
            under(project, Path(path))
        frame_keys = {(base["sequence"], ident) for ident in ids}
        if frame_keys & all_frames:
            raise ValueError("A source frame was counted twice")
        all_frames.update(frame_keys)
        groups[base["sequence"]] += 1
    pilot = read_index(member("pilot-ids.jsonl"))
    pilot_groups = Counter(dense[key]["sequence"] for key in pilot)
    if len(groups) != 7 or len(all_frames) != 450 or len(pilot_groups) != 7 or set(pilot_groups.values()) != {2}:
        raise ValueError("Unexpected source-video or pilot denominator")
    target = sorted(pilot if scope == "pilot" else dense)
    return member, arms, target


def infer(model, processor, row, project, output):
    import numpy as np
    from PIL import Image
    import torch

    with ExitStack() as stack:
        images = [stack.enter_context(Image.open(under(project, Path(p)))).convert("RGB") for p in row["frames"]]
        first = np.asarray(stack.enter_context(Image.open(under(project, Path(row["first_frame_mask"])))))
        if first.ndim != 2 or any(image.size != first.shape[::-1] for image in images):
            raise ValueError("Video frames and indexed mask geometry differ")
        ids = [int(i) for i in np.unique(first) if 0 < i < 255]
        if not ids:
            raise ValueError("First frame has no initialized objects")
        session = processor.init_video_session(video=images, inference_device="cuda", dtype=torch.bfloat16)
        processor.add_inputs_to_inference_session(inference_session=session, frame_idx=0, obj_ids=ids,
                                                  input_masks=[first == obj_id for obj_id in ids])
        model(inference_session=session, frame_idx=0)
        masks = None
        for result in model.propagate_in_video_iterator(session):
            if result.frame_idx == len(images) - 1:
                masks = processor.post_process_masks([result.pred_masks], [list(first.shape)], binarize=True)[0]
        if masks is None or list(session.obj_ids) != ids or list(masks.shape) != [len(ids), 1, *first.shape]:
            raise ValueError("Could not recover the last original frame for every initialized object")
        with output.open("xb") as f:
            np.savez_compressed(f, ids=np.array(ids), masks=masks[:, 0].cpu().numpy().astype(bool, copy=False))


def predict(project, spec, arms, target, output, model_dir, model_sha, model_manifest, manifest_sha, prior):
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    if torch.cuda.device_count() != 1 or torch.version.hip != spec["hip"]:
        raise ValueError("Use the single-DCU qualified video runtime")
    weights = pinned(model_dir / "model.safetensors", model_sha)
    if weights.name != "model.safetensors" or model_sha != spec["model_sha256"]:
        raise ValueError("Expected the registered SAM2.1 checkpoint")
    model_files = json.loads(pinned(model_manifest, manifest_sha).read_bytes())
    expected = {"config.json", "model.safetensors", "preprocessor_config.json",
                "processor_config.json", "video_preprocessor_config.json"}
    if set(model_files) != expected or model_files["model.safetensors"] != model_sha:
        raise ValueError("Expected the complete frozen SAM2.1 provider manifest")
    for name in sorted(expected - {"model.safetensors"}):
        pinned(model_dir / name, model_files[name])
    model = Sam2VideoModel.from_pretrained(model_dir, local_files_only=True, use_safetensors=True,
                                           torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    processor = Sam2VideoProcessor.from_pretrained(model_dir, local_files_only=True)
    results = {} if prior is None else reuse(project, spec, output, prior, manifest_sha)
    for step, key in enumerate(target):
        for arm in (POSITIONS if step % 2 == 0 else tuple(POSITIONS)[::-1]):
            if f"{arm}:{key}" in results:
                continue
            path = output / f"{key}-{arm}.npz"
            record = {"id": key, "arm": arm, "target_frame_id": arms[arm][key]["target_frame_id"]}
            try:
                with torch.inference_mode():
                    infer(model, processor, arms[arm][key], project, path)
                record.update(status="ok", file=path.name, sha256=sha256(path.read_bytes()).hexdigest())
            except (ValueError, TypeError, RuntimeError, OSError) as e:
                record.update(status="failed", error=type(e).__name__, detail=str(e).splitlines()[0][:160] if str(e) else "")
            results[f"{arm}:{key}"] = record
    step = f'{os.environ["SLURM_JOB_ID"]}.{os.environ["SLURM_STEP_ID"]}'
    with (output / "prediction-receipt.json").open("x", encoding="utf-8") as f:
        json.dump({"step": step, "gold_read": False, "model_sha256": model_sha,
                   "provider_manifest_sha256": manifest_sha, "results": results}, f)


def reuse(project, spec, output, prior, model_manifest_sha):
    from shutil import copyfile

    _, arms, pilot = read_plan(project, spec, "pilot")
    old = json.loads((prior / "prediction-receipt.json").read_bytes())
    job = old["step"]
    terminal = subprocess.check_output(["sacct", "-nP", "-j", job, "-o", "JobIDRaw,State,ExitCode"],
                                       text=True, timeout=15).splitlines()
    if (f"{job}|COMPLETED|0:0" not in terminal or old["model_sha256"] != spec["model_sha256"]
            or old["provider_manifest_sha256"] != model_manifest_sha or old["gold_read"] is not False
            or set(old["results"]) != {f"{arm}:{ident}" for ident in pilot for arm in POSITIONS}):
        raise ValueError("Cannot reuse this pilot under the full-set protocol")
    for result in old["results"].values():
        arm, ident = result["arm"], result["id"]
        if result["target_frame_id"] != arms[arm][ident]["target_frame_id"]:
            raise ValueError("Pilot used a different original frame")
        if result["status"] == "ok":
            name = f"{ident}-{arm}.npz"
            if result["file"] != name:
                raise ValueError("Unexpected file in pilot receipt")
            copyfile(pinned(prior / name, result["sha256"]), output / name)
    return old["results"]


def score(project, spec, member, arms, target, output, metric_source, metric_sha):
    import numpy as np
    from PIL import Image

    metrics_spec = importlib.util.spec_from_file_location("pinned_davis_metrics", pinned(metric_source, metric_sha))
    metrics = importlib.util.module_from_spec(metrics_spec)
    metrics_spec.loader.exec_module(metrics)
    preds = json.loads((output / "prediction-receipt.json").read_bytes())
    step = preds["step"]
    records = subprocess.check_output(["sacct", "-nP", "-j", step, "-o", "JobIDRaw,State,ExitCode"],
                                      text=True, timeout=15).splitlines()
    if f"{step}|COMPLETED|0:0" not in records or preds["gold_read"] is not False or preds["model_sha256"] != spec["model_sha256"]:
        raise ValueError("Original prediction was not terminal or changed model")
    gold = read_index(member("gold.private.jsonl"))
    if gold.keys() != arms["dense"].keys() or set(preds["results"]) - {f"{arm}:{key}" for arm in POSITIONS for key in target}:
        raise ValueError("Results contain rows outside the frozen denominator")
    grouped = {arm: defaultdict(list) for arm in POSITIONS}
    failed = Counter()
    for arm in POSITIONS:
        for key in target:
            row = arms[arm][key]
            reference = gold[key]
            obj_ids = reference["initialized_object_ids"]
            with Image.open(pinned(under(project, Path(reference["target_frame_mask"])), reference["target_mask_sha256"])) as image:
                actual = np.array(image)
            result = preds["results"].get(f"{arm}:{key}", {})
            pairs = [(0.0, 0.0)] * len(obj_ids)
            if result.get("status") == "ok":
                expected = f"{key}-{arm}.npz"
                if result["file"] != expected or result["target_frame_id"] != row["target_frame_id"]:
                    raise ValueError("Prediction does not bind its original final frame")
                with np.load(pinned(output / expected, result["sha256"]), allow_pickle=False) as bundle:
                    ids, masks = bundle["ids"].tolist(), bundle["masks"]
                    if len(ids) != len(set(ids)) or not set(obj_ids) <= set(ids) or masks.shape != (len(ids), *actual.shape) or masks.dtype != bool:
                        raise ValueError("Prediction tensor outside the declared masks")
                    pairs = [(float(metrics.db_eval_iou(actual == ident, masks[ids.index(ident)], actual == 255)),
                              float(metrics.db_eval_boundary(actual == ident, masks[ids.index(ident)], actual == 255)))
                             for ident in obj_ids]
            else:
                failed[arm] += 1
            grouped[arm][row["sequence"]].extend(pairs)
    per_arm = {arm: {video: {"J": mean(x for x, _ in pairs), "F": mean(y for _, y in pairs)}
                     for video, pairs in videos.items()} for arm, videos in grouped.items()}
    def jf(scores):
        return (scores["J"] + scores["F"]) / 2
    delta = {video: jf(per_arm["sparse"][video]) - jf(value) for video, value in per_arm["dense"].items()}
    return {"step": step, "clips": len(target), "videos": len(delta), "per_video": per_arm,
            "macro_jf_by_arm": {arm: mean(jf(value) for value in videos.values()) for arm, videos in per_arm.items()},
            "failed_by_arm": {arm: failed[arm] for arm in POSITIONS},
            "delta_by_video": delta, "macro_delta": mean(delta.values()),
            "three_frame_gate_passed": len(target) == 75 and mean(delta.values()) >= -0.02 and min(delta.values()) >= -0.05}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("verify", "predict", "score"))
    p.add_argument("project", type=Path)
    p.add_argument("claim", type=Path)
    p.add_argument("--scope", choices=("pilot", "full"), default="pilot")
    for name in ("output", "model", "metrics", "model-manifest", "prior-output"):
        p.add_argument("--" + name, type=Path)
    for name in ("claim", "model", "metrics", "model-manifest"):
        p.add_argument("--" + name + "-sha256", required=name == "claim")
    args = p.parse_args()
    project = args.project.resolve(strict=True)
    spec = json.loads(pinned(args.claim, args.claim_sha256).read_bytes())
    member, arms, target = read_plan(project, spec, args.scope)
    if args.action == "verify":
        receipt = {"pairs": len(target), "videos": len({arms["dense"][key]["sequence"] for key in target}),
                   "gold_read": False}
    elif args.action == "predict":
        if args.scope == "full" and not args.prior_output:
            p.error("Pass the terminal pilot to avoid resubmitting its fourteen clips")
        prior = under(project, args.prior_output) if args.prior_output else None
        return predict(project, spec, arms, target, under(project, args.output), under(project, args.model),
                       args.model_sha256, under(project, args.model_manifest), args.model_manifest_sha256, prior)
    else:
        receipt = score(project, spec, member, arms, target, under(project, args.output),
                        under(project, args.metrics), args.metrics_sha256)
        with (under(project, args.output) / "score.json").open("x", encoding="utf-8") as f:
            json.dump(receipt, f, allow_nan=False)
    print(json.dumps(receipt, allow_nan=False))


if __name__ == "__main__":
    main()
