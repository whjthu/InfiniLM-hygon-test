"""Independently verify the checkpoint emitted by a bounded Swift training run."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def verify(run, step_id, updates, total_steps, ranks, adapter_tensors, adapter_elements):
    import torch
    from safetensors import safe_open

    submission = read_json(run / "submission.json")
    result = read_json(run / "train-result.json")
    intent = read_json(run / "train-intent.json")
    update = read_json(run / "parameter-update.json")
    checkpoint = (run / "model-output" / f"checkpoint-{updates}").resolve(strict=True)
    if (submission["step"] != step_id or result["slurm"] != step_id or result["step"] != updates
            or Path(result["checkpoint"]).resolve(strict=True) != checkpoint or intent["steps"] != total_steps
            or intent["validation_updates"] != updates or len(intent["nodes"]) * 8 != ranks
            or update["global_step"] != updates or update["started_global_step"] != 0
            or update["initial_sha256"] == update["final_sha256"]):
        raise ValueError("Qualification intent, scheduler identity or observed updates do not agree")
    if torch.cuda.device_count() != 0:
        raise ValueError("Independent checkpoint verification requires a zero-device container")

    state = read_json(checkpoint / "trainer_state.json")
    if state["global_step"] != updates or state["max_steps"] != total_steps:
        raise ValueError("Training stopped at the wrong step or used a shortened scheduler")
    losses = [json.loads(line) for line in (run / "loss.jsonl").read_bytes().splitlines() if line.strip()]
    rows = [row for row in losses if "loss" in row]
    if ([row["global_step"] for row in rows] != list(range(1, updates + 1))
            or any(not math.isfinite(row["loss"]) or not math.isfinite(row["learning_rate"]) for row in rows)):
        raise ValueError("Incomplete or nonfinite optimizer update log")
    rng = sorted(checkpoint.glob("rng_state_*.pth"))
    if {p.name for p in rng} != {f"rng_state_{i}.pth" for i in range(ranks)}:
        raise ValueError("Checkpoint misses a rank RNG member")
    adapter = checkpoint / "adapter_model.safetensors"
    with safe_open(adapter, framework="pt", device="cpu") as src:
        shapes = [src.get_tensor(name).shape for name in src.keys()]
    if len(shapes) != adapter_tensors or sum(math.prod(shape) for shape in shapes) != adapter_elements:
        raise ValueError("Reloaded adapter tensor count or size differs")
    optimizer = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
    values = optimizer["state"].values()
    if len(values) != adapter_tensors or any(float(value["step"]) != updates for value in values):
        raise ValueError("Reloaded optimizer does not carry the requested step")
    schedule = torch.load(checkpoint / "scheduler.pt", map_location="cpu", weights_only=True)
    if schedule["last_epoch"] != updates:
        raise ValueError("Reloaded schedule cursor differs")
    names = ("adapter_config.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json")
    return {
        "step": step_id,
        "planned_updates": total_steps,
        "actual_updates": updates,
        "ranks": ranks,
        "adapter_tensors": len(shapes),
        "adapter_elements": adapter_elements,
        "optimizer_tensors": len(values),
        "losses": [row["loss"] for row in rows],
        "learning_rates": [row["learning_rate"] for row in rows],
        "checkpoint_members_sha256": {p.name: digest(p) for p in (checkpoint / name for name in names)},
        "rng_members_sha256": {p.name: digest(p) for p in rng},
        "data_sha256": intent["data"],
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("step")
    for name in ("updates", "total_steps", "ranks", "adapter_tensors", "adapter_elements"):
        parser.add_argument(name, type=int)
    args = parser.parse_args()
    print(json.dumps(verify(args.run, args.step, args.updates, args.total_steps, args.ranks,
                            args.adapter_tensors, args.adapter_elements), allow_nan=False))


if __name__ == "__main__":
    main()
