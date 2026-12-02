"""Compare MiniCPM's uninterrupted and independent resumed training evidence."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path

import dataset


def equal_tree(a, b, torch):
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_tree(a[key], b[key], torch) for key in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal_tree(x, y, torch) for x, y in zip(a, b))
    return a == b


def loss_rows(path, threshold):
    results = {}
    for row in dataset.read_manifest(path):
        if "loss" not in row or row["global_step"] <= threshold:
            continue
        key, value = row["global_step"], row["loss"]
        if key in results or not math.isfinite(value):
            raise ValueError("Repeated or nonfinite loss")
        results[key] = value
    return results


def validate_checkpoint(directory):
    receipt = json.loads((directory / "result.json").read_bytes())
    checkpoint = Path(receipt["checkpoint"]).resolve(strict=True)
    if not checkpoint.is_relative_to(directory.resolve()):
        raise ValueError("Result refers to another run's final checkpoint")
    for name, digest in receipt["checkpoint_sha256"].items():
        dataset.pinned(checkpoint, name, digest)
    return receipt, checkpoint


def compare(continuous, resumed, out, loss_atol):
    import torch
    from safetensors.torch import load_file

    if not 0 <= loss_atol <= 1e-3:
        raise ValueError("Loss tolerance is outside the frozen reproducibility window")
    before, expected = validate_checkpoint(continuous)
    after, observed = validate_checkpoint(resumed)
    source = after["resume_source"]
    old = Path(source["checkpoint"]).resolve(strict=True)
    if (before["data_receipt_sha256"] != after["data_receipt_sha256"] or before["ranks"] != after["ranks"] or
            before["model_manifest_sha256"] != after["model_manifest_sha256"] or before["slurm"] == after["slurm"] or
            before["slurm"] != source["original_step"] or old.parent != expected.parent or
            expected.name != observed.name):
        raise ValueError("The resumed run is not an independent continuation of this continuous run")
    start = source["global_step"]
    native_expected = loss_rows(continuous / "loss.jsonl", start)
    native_observed = loss_rows(resumed / "loss.jsonl", start)
    if (not native_expected or native_expected.keys() != native_observed.keys() or
            len(native_observed) != after["actual_optimizer_updates"]):
        raise ValueError("Resume loss does not cover the same frozen continuation")
    gaps = [dict(step=step, delta=abs(native_expected[step] - native_observed[step])) for step in native_expected]
    adapter = equal_tree(load_file(str(expected / "adapter_model.safetensors")),
                         load_file(str(observed / "adapter_model.safetensors")), torch)
    training_state = {}
    for name in ("optimizer.pt", "scheduler.pt"):
        left, right = (torch.load(path / name, map_location="cpu", weights_only=True) for path in (expected, observed))
        training_state[name] = equal_tree(left, right, torch)
    rng = {name: before["checkpoint_sha256"][name] == after["checkpoint_sha256"].get(name)
           for name in before["checkpoint_sha256"] if name.startswith("rng_state_")}
    metadata = [json.loads((item / "trainer_state.json").read_bytes()) for item in (expected, observed)]
    cursor = all(metadata[0][name] == metadata[1][name] for name in ("global_step", "epoch"))
    loss_pass = all(row["delta"] <= loss_atol for row in gaps)
    passed = adapter and all(training_state.values()) and len(rng) == before["ranks"] and all(rng.values()) and cursor and loss_pass
    result = dict(passed=passed, checkpoint_global_step=start, actual_optimizer_updates=after["actual_optimizer_updates"],
                  ranks=before["ranks"], continued_step=before["slurm"], restored_step=after["slurm"],
                  adapter_tensor_exact=adapter, full_optimizer_and_scheduler_exact=training_state,
                  rng_file_exact=rng, trainer_epoch_and_step_equal=cursor, loss_atol=loss_atol, loss_deltas=gaps,
                  exact_per_sample_cursor_trace=None)
    dataset.write(out, result)
    return passed


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("continuous", "resumed", "report"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--loss-atol", type=float, required=True)
    options = parser.parse_args()
    return 0 if compare(options.continuous, options.resumed, options.report, options.loss_atol) else 2


if __name__ == "__main__":
    raise SystemExit(main())
