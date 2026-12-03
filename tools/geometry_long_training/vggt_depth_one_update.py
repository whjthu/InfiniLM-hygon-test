"""One native update of a metric-depth residual with matched held-out development controls."""

from argparse import ArgumentParser
from hashlib import sha256
from time import monotonic
from pathlib import Path
import json
import os
import sys

from vggt_metric_depth import build_native, completion_head, estimate, load_item, release, training_loss


def identity(path):
    result = sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            result.update(data)
    return result.hexdigest()


def checked(path, expected):
    if identity(path) != expected:
        raise ValueError(f"Changed input: {path.name}")
    return path


def load_state(torch, path, size, fingerprint):
    if path.stat().st_size != size:
        raise ValueError("VGGT checkpoint size differs")
    return torch.load(checked(path, fingerprint), map_location="cpu", weights_only=True)


def metrics(torch, predictions, sparse, dense):
    observed = torch.isfinite(sparse) & (sparse > 0)
    held = torch.isfinite(dense) & (dense > 0) & ~observed
    result = {}
    for name, prediction in predictions.items():
        values = prediction[held]
        if not values.numel() or not torch.isfinite(values).all():
            raise ValueError("Missing or nonfinite predictions on the fixed development denominator")
        delta = values - dense[held]
        result[name] = {"n": values.numel(), "mae_m": float(delta.abs().mean()),
                        "rmse_m": float(delta.square().mean().sqrt()),
                        "max_anchor_error_m": float((prediction[observed] - sparse[observed]).abs().max())}
    return result


def gpu(project, case, output):
    import scipy.ndimage
    import torch

    if torch.cuda.device_count() != 1 or torch.version.hip != case["hip"]:
        raise ValueError("Original single-DCU DTK environment not present")
    upstream = project / case["upstream"]
    for name, pin in case["provider"].items():
        checked(upstream / "vggt" / name, pin)
    sys.path.insert(0, str(upstream))
    from vggt.models.vggt import VGGT

    splits, _ = release(project, case["dataset"], case["receipt_sha256"])
    if case["use"] != "isolated_research_single_update":
        raise ValueError("Training must bind the reviewed one-update purpose")
    torch.manual_seed(case["seed"])
    native = build_native(torch, VGGT, load_state, project / case["weights"], case["weight_bytes"], case["weight_sha256"]).cuda()
    head = completion_head(torch).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=case["lr"])
    cpu = lambda: {name: value.detach().cpu().clone() for name, value in head.state_dict().items()}
    initial = cpu()

    def tensors(item):
        rgb, sparse, dense = load_item(project, *item)
        inputs = torch.from_numpy(rgb).permute(2, 0, 1).cuda().float()[None] / 255
        return inputs, torch.from_numpy(sparse)[None, None].cuda(), torch.from_numpy(dense)[None, None].cuda(), sparse

    started = monotonic()
    rgb, sparse, dense, _ = tensors(splits["train"][case["train_index"]])
    output_depth, calibrated = estimate(torch, native, head, rgb, sparse)
    if not torch.equal(output_depth, calibrated):
        raise ValueError("Zero-initialized residual does not match its frozen calibrated control")
    loss = training_loss(torch, output_depth, sparse, dense)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
    if not loss.isfinite() or not grad > 0 or any(p.grad is not None for p in native.parameters()):
        raise ValueError("Invalid gradient or frozen backbone unexpectedly updated")
    optimizer.step()
    torch.cuda.synchronize()
    elapsed = monotonic() - started
    final = cpu()
    if not any(not torch.equal(value, final[name]) for name, value in initial.items()):
        raise ValueError("Optimizer did not change the head")
    state = output / "checkpoint-1.pt"
    torch.save({"head": final, "optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
                "device_rng": torch.cuda.get_rng_state(), "global_step": 1}, state)
    arms = []
    with torch.no_grad():
        for index in case["development_indices"]:
            rgb, sparse, dense, host = tensors(splits["dev"][index])
            locations = scipy.ndimage.distance_transform_edt(host == 0, return_distances=False, return_indices=True)
            nearest = torch.from_numpy(host[tuple(locations)])[None, None].cuda()
            fitted, calibrated = estimate(torch, native, head, rgb, sparse)
            arms.append(metrics(torch, {"nearest": nearest, "calibrated": calibrated, "learned": fitted}, sparse, dense))
    report = {"step": f'{os.environ["SLURM_JOB_ID"]}.{os.environ["SLURM_STEP_ID"]}', "optimizer_updates": 1,
              "checkpoint_sha256": identity(state), "loss": float(loss), "gradient_norm": float(grad),
              "one_updated_step_seconds": elapsed, "development": arms, "test_targets_read": False}
    write(output / "train-result.json", report)


def write(path, report):
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False)


def readback(output, expected):
    import torch

    if torch.cuda.device_count():
        raise ValueError("Independent readback uses no DCUs")
    result = json.loads((output / "train-result.json").read_bytes())
    if result["step"] != expected or result["optimizer_updates"] != 1 or result["test_targets_read"] is not False:
        raise ValueError("Original training result is not the reviewed one-update scope")
    state = torch.load(checked(output / "checkpoint-1.pt", result["checkpoint_sha256"]), map_location="cpu", weights_only=True)
    head = completion_head(torch)
    head.load_state_dict(state["head"], strict=True)
    optimizer = torch.optim.AdamW(head.parameters())
    optimizer.load_state_dict(state["optimizer"])
    if state["global_step"] != 1 or len(optimizer.state) != len(list(head.parameters())) or any(
            int(item["step"]) != 1 for item in optimizer.state.values()):
        raise ValueError("Restored optimizer checkpoint step differs")
    write(output / "independent-readback.json", {"source_step": expected, "restored_optimizer_step": 1,
          "reloaded_tensors": len(state["head"]), "rng_members": ["cpu_rng", "device_rng"],
          "checkpoint_sha256": result["checkpoint_sha256"], "new_training_updates": 0})


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "readback"))
    for name in ("project", "plan", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--original-step")
    args = p.parse_args()
    case = json.loads(checked(args.plan, args.plan_sha256).read_bytes())
    if args.action == "train":
        return gpu(args.project, case, args.output)
    if not args.original_step:
        p.error("Pass the terminal step after independent scheduler accounting")
    readback(args.output, args.original_step)


if __name__ == "__main__":
    main()
