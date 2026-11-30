"""Independently check ratchet continuation and reopen native state without GPU."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys


FILES = {"optimizer.bin", "pytorch_lora_weights.safetensors", "random_states_0.pkl", "scheduler.bin"}
ADAPTER = "pytorch_lora_weights.safetensors"
RESTORED = "5cdf1de08d5315be0dfde3d8f9672e5fce1eab28b993ad5b4f251c3d7ddee2bd"
HEX = re.compile(r"[a-f0-9]{64}")


def need(valid, reason):
    if not valid:
        raise ValueError(reason)


def member(path, ceiling=64 << 20, keep=False):
    need(path.resolve(strict=True) == path and stat.S_ISREG(path.lstat().st_mode), "CANONICAL_FILE")
    name_before = path.stat()
    digest = sha256()
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)), "rb") as stream:
        first = os.fstat(stream.fileno())
        need(stat.S_ISREG(first.st_mode) and 0 < first.st_size <= ceiling, "EXPECTED_MEMBER_EXTENT")
        raw = stream.read(ceiling + 1) if keep else None
        if keep:
            digest.update(raw)
        else:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        last = os.fstat(stream.fileno())
    identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    need(identity(first) == identity(last) and identity(name_before) == identity(path.stat())
         and (os.name == "nt" or identity(first) == identity(name_before))
         and (not keep or len(raw) == first.st_size), "MEMBER_CHANGED_DURING_READ")
    return raw if keep else {"bytes": first.st_size, "SHA256": digest.hexdigest()}


def document(path, digest=None):
    raw = member(path, ceiling=1 << 20, keep=True)
    need(digest is None or sha256(raw).hexdigest() == digest, "EXACT_SMALL_DOCUMENT_DIGEST")
    return json.loads(raw)


def inventory(root):
    need(root.resolve(strict=True) == root and {p.name for p in root.iterdir()} == FILES, "EXACT_FOUR_CP_MEMBERS")
    return {name: member(root / name) for name in sorted(FILES)}


def review(root, pin, request, *, tensors):
    data = document(root / "result.json", pin)
    need(data["request"] == request and data["state"] == "NATIVE_RATCHET_CP3_PASS"
         and (data["actual_optimizer_updates"], data["planned_updates"], data["nominal_steps"]) == (2, 2, 25),
         "EXACT_NATIVE_CP3_SCOPE")
    native = root / "native"
    restore = document(native / "cp1-restore.json")
    need(restore == data["restore"] and restore["adapter_SHA256"] == RESTORED
         and restore["global_step"] == restore["scheduler_last_epoch"] == 1
         and restore["applied_lr"] == 1e-4 and 0 < restore["adamw_slot_count"] <= 1120, "EXACT_CP1_RESTORE_WITNESS")
    previous = RESTORED
    views = set()
    checkpoints = {}
    for step, record in zip((2, 3), data["updates"], strict=True):
        forward = document(native / f"before-forward-{step}.json")
        need(document(native / f"adamw-{step}.json") == record and record["global_step"] == step
             and record["before_SHA256"] == previous and record["after_SHA256"] != previous
             and HEX.fullmatch(record["after_SHA256"]) and record["applied_lr"] == 1e-4
             and record["planned_scheduler_steps"] == 25 and record["skipped"] is False
             and record["changed_tensors"] > 0 and forward["role"] == record["consumed_role"],
             "EXACT_REAL_UPDATE_AND_FORWARD_CHAIN")
        views.add(forward["role"])
        previous = record["after_SHA256"]
        folder = native / f"checkpoint-{step}"
        exact = inventory(folder)
        need(exact == data["checkpoint_members"][str(step)], "EXACT_NATIVE_OUTPUT_MEMBER_PINS")
        checkpoints[str(step)] = reopen(folder, step, restore["adamw_slot_count"]) if tensors else exact
        if tensors:
            need(inventory(folder) == exact, "CP_CHANGED_DURING_CPU_DESERIALIZATION")
    need(views == {"view-00-rgb.png", "view-01-rgb.png"} and set(data["checkpoint_members"]) == {"2", "3"},
         "EXACT_TWO_DISTINCT_PREDECLARED_TRAINING_VIEWS")
    if tensors:
        need(checkpoints["2"]["adapter_named_shapes_SHA256"] == checkpoints["3"]["adapter_named_shapes_SHA256"]
             and checkpoints["2"]["adapter_logical_SHA256"] != checkpoints["3"]["adapter_logical_SHA256"]
             and adapter(native / ADAPTER)[1] == checkpoints["3"]["adapter_logical_SHA256"],
             "CP2_CP3_ADAPTER_LOGICAL_IDENTITY")
    return checkpoints


def adapter(path):
    from safetensors.torch import load_file
    import torch

    values = load_file(str(path), device="cpu")
    shapes = []
    digest = sha256()
    need(len(values) == 1120, "EXACT_1120_NATIVE_LORA_TENSORS")
    for name, tensor in sorted(values.items()):
        need(tensor.device.type == "cpu" and tensor.is_floating_point() and torch.isfinite(tensor).all().item(),
             "FINITE_CPU_ADAPTER_TENSORS")
        projection = [name, str(tensor.dtype), list(tensor.shape)]
        tag = json.dumps(projection, separators=(",", ":")).encode()
        digest.update(str(len(tag)).encode() + b":" + tag)
        digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
        shapes.append(projection)
    return sha256(json.dumps(shapes, separators=(",", ":")).encode()).hexdigest(), digest.hexdigest()


def reopen(path, step, slots):
    import numpy as np
    import torch
    from torch.serialization import clear_safe_globals, get_safe_globals, safe_globals

    clear_safe_globals()
    need(not get_safe_globals(), "EXACT_INITIAL_WEIGHTS_ONLY_ALLOWLIST")
    optimizer = torch.load(path / "optimizer.bin", map_location="cpu", weights_only=True)
    scheduler = torch.load(path / "scheduler.bin", map_location="cpu", weights_only=True)
    groups, state = optimizer["param_groups"], optimizer["state"]
    need(len(groups) == 1 and len(set(groups[0]["params"])) == len(groups[0]["params"]) == 1120
         and set(state) <= set(groups[0]["params"]) and len(state) == slots and groups[0]["lr"] == 1e-4,
         "EXACT_ADAMW_CPU_GROUP_AND_SLOTS")
    for item in state.values():
        left, right = item["exp_avg"], item["exp_avg_sq"]
        need(item["step"].device.type == "cpu" and item["step"].item() == step
             and left.device.type == right.device.type == "cpu" and left.shape == right.shape
             and torch.isfinite(left).all().item() and torch.isfinite(right).all().item(), "EXACT_FINITE_ADAMW_STEP_MOMENTS")
    need(scheduler["last_epoch"] == step and scheduler["_step_count"] == step + 1
         and scheduler["_last_lr"] == scheduler["base_lrs"] == [1e-4], "EXACT_CONSTANT_SCHEDULER_STATE")
    reconstruction = np.core.multiarray._reconstruct
    symbols = [(reconstruction, "numpy.core.multiarray._reconstruct"),
               (reconstruction, "numpy._core.multiarray._reconstruct"),
               np.ndarray, np.dtype, type(np.dtype("uint32"))]
    with safe_globals(symbols):
        rng = torch.load(path / "random_states_0.pkl", map_location="cpu", weights_only=True)
    need(not get_safe_globals() and set(rng) == {"step", "random_state", "numpy_random_seed",
                                              "torch_manual_seed", "torch_cuda_manual_seed"}, "EXACT_ACCELERATE_RNG_KEYS")
    cpu, hip = rng["torch_manual_seed"], rng["torch_cuda_manual_seed"]
    need(type(rng["step"]) is int and rng["step"] > 0 and type(rng["random_state"]) is tuple
         and type(rng["numpy_random_seed"]) is tuple and cpu.device.type == "cpu" and cpu.dtype == torch.uint8
         and tuple(cpu.shape) == (5056,) and type(hip) is list and len(hip) == 1
         and hip[0].device.type == "cpu" and hip[0].dtype == torch.uint8 and tuple(hip[0].shape) == (16,),
         "EXACT_ACCELERATE_RNG_STRUCTURE")
    shapes, logical = adapter(path / ADAPTER)
    return dict(step=step, optimizer_slots=slots, scheduler_last_epoch=step, applied_lr=1e-4,
                adapter_named_shapes_SHA256=shapes, adapter_logical_SHA256=logical, adapter_tensors=1120,
                rng_members=5, saved_accelerator_step=rng["step"], device_RNG_applied=False)


def readonly(path):
    need(path.resolve(strict=True) == path and os.statvfs(path).f_flag & os.ST_RDONLY,
         "EXACT_EFFECTIVE_READONLY_MOUNT")


def main(role, request, step, *tail):
    need(re.fullmatch(r"[a-f0-9]{32}", request)
         and step == os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"]
         and not os.environ.get("SLURM_STEP_GPUS") and all(os.environ.get(n) == "-1" for n in
             ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")), "EXACT_ZERO_DEVICE_ROLE")
    import accelerate
    import accelerate.accelerator
    import accelerate.tracking
    import diffusers
    import torch
    import transformers

    versions = {}
    for package, version, pin in (
        (diffusers, "0.39.0", "27b79203d8e25aa693aefceed1a03838b51cfe6359317e16cb50e941a79e2ac9"),
        (transformers, "5.12.1", "135ddabaeed9a78e2a40f5fd5ec948361b59650c96ce9222cba011826ee17632"),
        (accelerate, "1.14.0", None),
    ):
        path = Path(package.__file__)
        readonly(path)
        need(path == Path("/training-runtime/site") / package.__name__ / "__init__.py"
             and package.__version__ == version and (pin is None or member(path)["SHA256"] == pin),
             "EXACT_MOUNTED_IMPORTED_RUNTIME_PROVIDER")
        versions[package.__name__] = version
    for provider, name, digest in (
        (accelerate.accelerator, "accelerator.py", "47088e0ab3bf21eec97e16afa14595e1db511f6ead9ab85c4eaa5f6f66fe5e61"),
        (accelerate.tracking, "tracking.py", "0b88474247d78f013bc2e3421ad336965d118bd36a5db61d5eaaa25bf931999a"),
    ):
        path = Path(provider.__file__)
        readonly(path)
        need(path == Path("/training-runtime/site/accelerate") / name and member(path)["SHA256"] == digest,
             "EXACT_ACCELERATE_TRAINER_TRACKER_PROVIDER")
    need(not torch.cuda.is_initialized() and torch.cuda.device_count() == 0, "ZERO_VISIBLE_AND_UNINITIALIZED")
    value = dict(role=role, request=request, step=step, runtime=versions)
    if role == "pre-runtime":
        need(not tail, "NO_UNEXPECTED_PREFLIGHT_ARGS")
        for directory in ("/scope", "/pipeline-spec", "/framework", "/stock-trainer.py",
                          "/ratchet-input", "/original-state"):
            readonly(Path(directory))
        cp = inventory(Path("/original-state/checkpoint-1"))
        need(cp == document(Path("/scope/ORIGINAL-5777.json"))["files"], "EXACT_ORIGINAL_5777_CP1")
        from ratchet_input import dataset

        dataset(Path("/ratchet-input"), Path("/tmp/ratchet-preflight"))
        subprocess.run([sys.executable, "-B", "/scope/run.py", "verify-source", "--trainer", "/stock-trainer.py",
                        "--backend", "/framework/gencuda/backends/sdxl_training.py"],
                       check=True, stdout=sys.stderr, timeout=15)
        value.update(CP1_members=len(cp), static_source_verified=True, train_rows=3)
    elif role == "cpu-state":
        pin, = tail
        readonly(Path("/readback"))
        states = review(Path("/readback"), pin, request, tensors=True)
        value.update(scientific_result_SHA256=pin, checkpoints=states, native_CPU_state_checked=True)
    else:
        raise ValueError("CPU_ROLE")
    need(not torch.cuda.is_initialized(), "NO_GPU_INITIALIZATION")
    return dict(value, actual_GPU_initialization=False)


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:]), sort_keys=True, allow_nan=False))
