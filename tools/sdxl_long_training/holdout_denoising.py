"""Archive terminal SDXL adapters and compare them on a frozen blind image split."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from checkpoint import verify
from data import digest, identity, sample_seeds, write
from launch import original_terminal
from worker import build, device_pci, forward


def read(path):
    return json.loads(path.read_bytes())


def checked_arm(run):
    receipt = read(run / "submission.json")
    terminal = original_terminal(receipt)
    result = read(run / "result.json")
    config = read(run / "device-config.json")
    checkpoint = Path(result["checkpoint"]).resolve(strict=True)
    if (result["step"] != receipt["step"] or checkpoint.parent != run or result["final_step"] != result["target_steps"]
            or result["actual_optimizer_updates"] != result["final_step"] - result["first_step"]
            or result["actual_optimizer_updates"] <= 0 or result["initial_adapter_sha256"] == result["final_adapter_sha256"]
            or digest(run / "loss.jsonl") != result["loss_sha256"]):
        raise ValueError("Terminal step, checkpoint or training journal differs")
    metadata = verify(checkpoint, result["signature"])
    if metadata["step"] != result["final_step"] or metadata["world"] != result["world"]:
        raise ValueError("Checkpoint optimizer progress differs from the terminal result")
    files = {name: metadata["members"][name] for name in ("adapter.safetensors", "pytorch_lora_weights.safetensors")}
    return {"step": receipt["step"], "terminal": terminal, "updates": result["actual_optimizer_updates"],
            "learning_rate": config["learning_rate"], "checkpoint": str(checkpoint), "files": files,
            "training_result_sha256": digest(run / "result.json")}, config


def archive(root, arm):
    root.mkdir(parents=True, exist_ok=True)
    target = root / arm["step"]
    card = dict(arm, scope="verified trained SDXL attention LoRA", generation_quality_verified=False)
    if target.exists():
        if read(target / "model-card.json") != card or any(digest(target / n) != h for n, h in arm["files"].items()):
            raise ValueError("Existing archive differs from the checked source")
        return str(target)
    with TemporaryDirectory(dir=root, prefix=".sdxl-") as tmp:
        staging = Path(tmp) / "release"
        staging.mkdir()
        for name, expected in arm["files"].items():
            copy = staging / name
            shutil.copyfile(Path(arm["checkpoint"]) / name, copy)
            if digest(copy) != expected:
                raise ValueError("Adapter bytes changed during archive")
        write(staging / "model-card.json", card)
        staging.rename(target)
    return str(target)


def plan(arms, archive_root, output, sample_count):
    prepared = [checked_arm(run.resolve(strict=True)) for run in arms]
    _, config = prepared[0]
    keys = ("weights", "weights_manifest_sha", "seed", "manifest_sha", "data_root", "resolution", "objective")
    if len({a["step"] for a, _ in prepared}) != len(prepared) or any(
            any(conf[k] != config[k] for k in keys) for _, conf in prepared):
        raise ValueError("Comparison arms must share one model, source dataset, and denoising recipe")
    admitted = Path(config["admitted"])
    if digest(admitted) != config["admitted_sha"]:
        raise ValueError("Frozen data admission changed")
    data = read(admitted)
    reserved = {r["sha256"] for split in ("train", "dev") for r in data[split]}
    test = sorted(data["test"], key=lambda r: identity([config["seed"], "blind-denoising-v1", r["id"]]))
    if not 0 < sample_count <= len(test) or len({r["sha256"] for r in test}) != len(test) or reserved.intersection(
            r["sha256"] for r in test):
        raise ValueError("Blind images overlap or cannot supply the requested count")
    scoped_arms = {a["step"]: dict(a, archive=archive(archive_root, a)) for a, _ in prepared}
    output.mkdir()
    write(output / "plan.json", {"config": {k: config[k] for k in keys}, "arms": scoped_arms,
          "admitted_sha256": config["admitted_sha"], "samples": test[:sample_count],
          "scope": "paired fixed test-image denoising MSE at identical seeds for base and adapters"})
    return {"plan_sha256": digest(output / "plan.json"), "samples": sample_count,
            "arms": scoped_arms, "metric": "denoising MSE"}


def evaluate(output, expected, parent):
    import torch
    from safetensors.torch import load_file

    path = output / "plan.json"
    if digest(path) != expected or os.environ.get("SLURM_JOB_ID") != parent:
        raise ValueError("Evaluation plan or Slurm parent differs")
    step = os.environ.get("SLURM_STEP_ID", "")
    if not step.isdecimal() or torch.cuda.device_count() != 1 or torch.version.hip is None:
        raise ValueError("One owned visible DCU is required")
    write(output / "evaluation-step.json", {"step": f"{parent}.{step}", "pci": device_pci(0), "plan_sha256": expected})
    doc = read(path)
    config = doc["config"]
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.manual_seed(config["seed"])
    pipeline, schedule, _, _, set_adapter = build(config, device, torch)
    unet = pipeline.unet.eval()
    root = Path(config["data_root"])
    values = {}
    for name, arm in [("base", None), *doc["arms"].items()]:
        if arm:
            member = Path(arm["archive"]) / "adapter.safetensors"
            if digest(member) != arm["files"][member.name]:
                raise ValueError("Archived adapter hash differs")
            unet.enable_adapters()
            set_adapter(unet, load_file(str(member), device="cpu"))
        else:
            unet.disable_adapters()
        rows = []
        with torch.no_grad(), (output / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
            for i, row in enumerate(doc["samples"]):
                value = None
                error = None
                try:
                    value = float(forward(config, row, sample_seeds(config["seed"], -2, i), unet, pipeline,
                                          schedule, root, device, torch).item())
                    if not math.isfinite(value):
                        value, error = None, "nonfinite_loss"
                except (OSError, ValueError, RuntimeError) as problem:
                    error = type(problem).__name__
                rows.append(value)
                stream.write(json.dumps({"id": row["id"], "mse": value, "error": error}, allow_nan=False) + "\n")
                stream.flush()
        values[name] = rows
    score = {}
    for name, items in values.items():
        paired = [(a, b) for a, b in zip(values["base"], items, strict=True) if a is not None and b is not None]
        score[name] = {"planned": len(items), "failed": items.count(None), "paired": len(paired),
                       "mean_mse": sum(items) / len(items) if None not in items else None,
                       "base_mse_on_pairs": sum(a for a, _ in paired) / len(paired) if paired else None,
                       "delta_mse_on_pairs": sum(b-a for a, b in paired) / len(paired) if paired else None,
                       "rows_sha256": digest(output / f"{name}.jsonl")}
    write(output / "result.json", {"step": f"{parent}.{step}", "plan_sha256": expected, "scores": score,
          "metric": "denoising MSE", "generation_quality_verified": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    stage = sub.add_parser("plan")
    stage.add_argument("output", type=Path)
    stage.add_argument("archive", type=Path)
    stage.add_argument("--run", type=Path, action="append", required=True)
    stage.add_argument("--samples", type=int, required=True)
    worker = sub.add_parser("evaluate")
    worker.add_argument("output", type=Path)
    worker.add_argument("plan_sha256")
    worker.add_argument("parent")
    args = parser.parse_args()
    if args.action == "plan":
        print(json.dumps(plan(args.run, args.archive, args.output, args.samples), allow_nan=False))
    else:
        evaluate(args.output, args.plan_sha256, args.parent)


if __name__ == "__main__":
    main()
