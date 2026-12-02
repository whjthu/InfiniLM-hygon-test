"""Read two finished SDXL objective arms without starting a training or evaluation job."""

import argparse
import json
import math
from pathlib import Path

from checkpoint import verify
from data import digest, rows
from launch import original_terminal


def read(run, member):
    return json.loads((run / member).read_bytes())


def arm(run):
    step = read(run, "submission.json")
    terminal = original_terminal(step)
    config = read(run, "device-config.json")
    result = read(run, "worker-result.json")
    sequence = rows(run / "loss.jsonl")
    train = [item for item in sequence if "loss" in item]
    dev = [item for item in sequence if "eval_loss" in item]
    begin, end = result["first_step"], result["final_step"]
    if (result["step"] != step["step"] or not result["actual_optimizer_updates"] == end - begin > 0
            or result["initial_adapter_sha256"] == result["final_adapter_sha256"]
            or [item["global_step"] for item in train] != list(range(begin + 1, end + 1))
            or any(not math.isfinite(item["loss"]) or not math.isfinite(item["grad_norm"])
                   or item["grad_norm"] <= 0 for item in train)):
        raise ValueError(f"Training update or checkpoint evidence differs in {run.name}")
    if not dev or any(not math.isfinite(item["eval_loss"]) for item in dev):
        raise ValueError(f"Expected finite development loss in {run.name}")
    final = Path(result["checkpoint"])
    if final.resolve(strict=True).parent != run:
        raise ValueError("Checkpoint path escaped the observed run")
    checkpoint = verify(final, result["signature"])
    if (checkpoint["world"], checkpoint["step"], checkpoint["last_batch_sha256"]) != (
            result["world"], end, train[-1]["batch_sha256"]):
        raise ValueError("Checkpoint progress does not match the terminal journal")
    return config, result, train, dev, read(run, "rank-topology.json"), terminal, checkpoint


def compare(control, candidate):
    a, b = arm(control), arm(candidate)
    recipe = ("scope", "weights_manifest_sha", "steps", "seed", "resolution", "batch", "save_steps", "learning_rate", "nodes")
    if (any(a[0][key] != b[0][key] for key in recipe) or a[0]["manifest_sha"] != b[0]["manifest_sha"]
            or a[0].get("objective", "native-mse") != "native-mse"
            or b[0].get("objective") != "foreground-weighted-mse"
            or a[1]["initial_adapter_sha256"] != b[1]["initial_adapter_sha256"]
            or b[0]["reference_initial_adapter"] != a[1]["initial_adapter_sha256"]
            or a[1]["step"] == b[1]["step"] or a[4] != b[4]):
        raise ValueError("Paired objective comparison requires the same input, topology and initial adapter")
    train_pairs = list(zip(a[2], b[2], strict=True))
    dev_pairs = list(zip(a[3], b[3], strict=True))
    if (any((left["global_step"], left["batch_sha256"]) != (right["global_step"], right["batch_sha256"])
            for left, right in train_pairs)
            or any((left["global_step"], left["eval_plan_sha256"], left["eval_samples"]) !=
                   (right["global_step"], right["eval_plan_sha256"], right["eval_samples"])
                   for left, right in dev_pairs)
            or a[1]["final_adapter_sha256"] == b[1]["final_adapter_sha256"]):
        raise ValueError("Actual sample identity differs or the objectives did not change the adapter")
    reports = {}
    for kind, directory, data in (("control", control, a), ("candidate", candidate, b)):
        reports[kind] = dict(slurm=data[5], optimizer_updates=data[1]["actual_optimizer_updates"],
                             checkpoint=data[1]["checkpoint"], adapter_sha256=data[6]["members"]["adapter.safetensors"],
                             loss_journal_sha256=digest(directory / "loss.jsonl"))
    return dict(paired_steps=len(train_pairs), initial_adapter_sha256=a[1]["initial_adapter_sha256"],
                foreground_weight=b[0]["foreground_weight"], observed_arms=reports,
                development_loss=[dict(step=left["global_step"], images=left["eval_samples"],
                                       native_mse=left["eval_loss"], weighted_training_mse=right["eval_loss"])
                                  for left, right in dev_pairs],
                holdout_generation_executed=False, formal_domain_credit=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = compare(args.control.resolve(strict=True), args.candidate.resolve(strict=True))
    with args.output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, sort_keys=True, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
