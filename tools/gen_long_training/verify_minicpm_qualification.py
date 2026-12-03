"""Independently reopen a completed MiniCPM qualification checkpoint on the CPU."""

from argparse import ArgumentParser
from contextlib import nullcontext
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
    init = result.get("init_adapter_source")
    expected_init = case.get("init_adapter")
    if bool(init) != bool(expected_init):
        raise ValueError("The checkpoint did not use the expected initialization mode")
    source = None
    if expected_init:
        if (any(init.get(k) != v for k, v in expected_init.items())
                or init["adapter_files_sha256"] != case["parent_checkpoint_hashes"]):
            raise ValueError("Mismatch in the observed archived initializer")
        source = pinned(Path(init["path"]), "adapter_model.safetensors",
                        case["parent_checkpoint_hashes"]["adapter_model.safetensors"])
    ordered_losses = [train[step] for step in sorted(train)]
    target = checkpoint / "adapter_model.safetensors"
    changed, nonzero_lora_b, tensors, parameters = 0, 0, 0, 0
    initial = safe_open(str(source), framework="pt", device="cpu") if source else nullcontext()
    with (initial as before,
          safe_open(str(target), framework="pt", device="cpu") as after):
        names = after.keys()
        if not names or (before is not None and names != before.keys()) or not all("lora_" in name for name in names):
            raise ValueError("Adapter trainable tensor inventory changed")
        for name in names:
            b = after.get_tensor(name)
            if not torch.isfinite(b).all():
                raise ValueError("Adapter contains non-finite values")
            if before is not None:
                a = before.get_tensor(name)
                if a.shape != b.shape:
                    raise ValueError("Archived adapter tensor shape changed")
                changed += not torch.equal(a.to(dtype=b.dtype), b)
            nonzero_lora_b += ".lora_B." in name and bool(torch.count_nonzero(b))
            tensors += 1
            parameters += b.numel()
    if not (changed if source else nonzero_lora_b):
        raise ValueError("No change from the archived adapter or fresh zero-initialized LoRA B was observed")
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
                       images_per_step=rows, tensors=tensors, parameters=parameters,
                       changed_tensors=changed if source else None, nonzero_lora_b_tensors=nonzero_lora_b,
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
