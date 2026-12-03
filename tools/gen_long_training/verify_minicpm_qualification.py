"""Independently reopen a completed MiniCPM qualification checkpoint on the CPU."""

from argparse import ArgumentParser
from pathlib import Path
import json
import math

from dataset import file_hash, pinned, write
from resume_check import loss_rows, validate_checkpoint


def verify(run, review_claim, output):
    import torch
    from safetensors import safe_open

    claim = json.loads(review_claim.read_bytes())
    case, = claim["jobs"].values()
    result, checkpoint = validate_checkpoint(run)
    updates = case["pilot_updates"]
    if (result["actual_optimizer_updates"] != updates or result["ranks"] != case["cards"]
            or result["data_receipt_sha256"] != case["dataset_sha256"]):
        raise ValueError("Checkpoint belongs to a different pilot")
    state = json.loads((checkpoint / "trainer_state.json").read_bytes())
    train = loss_rows(run / "loss.jsonl", 0)
    if (state["global_step"] != updates or state["max_steps"] != case["steps"]
            or list(train) != list(range(1, updates + 1))):
        raise ValueError("Trainer state or loss does not cover the planned pilot updates")
    init = result["init_adapter_source"]
    if (any(init.get(k) != v for k, v in case["init_adapter"].items())
            or init["adapter_files_sha256"] != case["parent_checkpoint_hashes"]):
        raise ValueError("Mismatch in the observed archived initializer")
    ordered_losses = [train[step] for step in sorted(train)]
    source = pinned(Path(init["path"]), "adapter_model.safetensors",
                    case["parent_checkpoint_hashes"]["adapter_model.safetensors"])
    target = checkpoint / "adapter_model.safetensors"
    changed, tensors, parameters = 0, 0, 0
    with (safe_open(str(source), framework="pt", device="cpu") as before,
          safe_open(str(target), framework="pt", device="cpu") as after):
        names = before.keys()
        if not names or names != after.keys() or not all("lora_" in name for name in names):
            raise ValueError("Adapter trainable tensor inventory changed")
        for name in names:
            a, b = before.get_tensor(name), after.get_tensor(name)
            if a.shape != b.shape or not torch.isfinite(b).all():
                raise ValueError("Adapter tensor shape or values are invalid")
            changed += not torch.equal(a.to(dtype=b.dtype), b)
            tensors += 1
            parameters += b.numel()
    if not changed:
        raise ValueError("Loaded adapter did not change")
    optimizer = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
    scheduler = torch.load(checkpoint / "scheduler.pt", map_location="cpu", weights_only=True)
    states = optimizer["state"]
    actual_updates = {float(entry["step"]) for entry in states.values()}
    if (not states or actual_updates != {updates} or scheduler["last_epoch"] != updates
            or not all(math.isfinite(lr) and lr > 0 for lr in scheduler["_last_lr"])):
        raise ValueError("Cannot recover the expected optimizer and scheduler update")
    rows = result["pilot"]["images_per_step"]
    if (len(rows) != updates or any(row["draws"] != case["global_batch"] for row in rows)
            or result["pilot"]["horizon"] != case["steps"]):
        raise ValueError("Pilot receipt omits sampled images or scheduler horizon")
    write(output, dict(schema=1, step=result["slurm"], training_receipt_sha256=file_hash(run / "result.json"),
                       claim_sha256=file_hash(review_claim), steps=updates, losses=ordered_losses,
                       images_per_step=rows, tensors=tensors, parameters=parameters, changed_tensors=changed,
                       optimizer_parameter_states=len(states), scheduler_last_epoch=scheduler["last_epoch"],
                       scheduler_last_lr=scheduler["_last_lr"], checkpoint_sha256=result["checkpoint_sha256"]))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("run", "claim", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    output = args.output.resolve()
    if output.parent != run or output.exists():
        parser.error("Expected a new readback receipt in the original run")
    verify(run, args.claim.resolve(strict=True), output)


if __name__ == "__main__":
    main()
