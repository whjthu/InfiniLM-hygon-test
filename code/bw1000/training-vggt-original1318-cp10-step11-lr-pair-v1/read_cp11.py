"""Independent zero-GRES CPU readback of authenticated CP11 checkpoint bytes."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat

from experiment import RATES, need, pair, project
from worker import REFERENCE, backend_runtime, readonly, reference_helper


def same_fd(path, receipt, torch):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
    readonly(path)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(fd)
        identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_uid)
        need(stat.S_ISREG(before.st_mode) and 0 < before.st_size == receipt["cp11_bytes"] <= 3 << 30
             and os.fstatvfs(fd).f_flag & os.ST_RDONLY, "EXACT_BOUNDED_READONLY_CP11_FD")
        h, size = sha256(), 0
        for data in iter(lambda: stream.read(8 << 20), b""):
            size += len(data)
            need(size <= before.st_size, "CP11_UNEXPECTED_GROWTH")
            h.update(data)
        need(size == before.st_size and h.hexdigest() == receipt["cp11_SHA256"]
             and identity(os.fstat(fd)) == identity(before), "EXACT_SHA_BEFORE_CP11_DESERIALIZATION")
        stream.seek(0)
        # This is the frozen project-native checkpoint schema, published by the owned prior GPU job.
        payload = torch.load(stream, map_location="cpu", weights_only=False)
        need(identity(before) == identity(os.fstat(fd)) == identity(path.lstat()), "EXACT_SAME_CP11_FD_AFTER_LOAD")
    return payload


def inspect(backend, torch, path, receipt):
    payload = same_fd(path, receipt, torch)
    result = project(backend, payload, 11)
    backend._vggt_validate_rng(payload["rng"], torch, [0], native=False)
    state = payload["state"]
    places = state["optimizer_placements"]
    need(all(set(slot) == {"step", "exp_avg", "exp_avg_sq"} and slot["step"] in {"cpu", "cuda:0"}
             and slot["exp_avg"] == slot["exp_avg_sq"] == "cuda:0" for slot in places.values()),
         "EXACT_RECORDED_ORIGINAL_ADAMW_DEVICE_PLACEMENT")
    need(all(v.device.type == "cpu" and torch.isfinite(v).all().item() for v in state["camera_head"].values()),
         "EXACT_FINITE_CPU_CAMERA_STATE")
    for values in state["optimizer"]["state"].values():
        left, right = values["exp_avg"], values["exp_avg_sq"]
        need(left.device.type == right.device.type == "cpu" and left.shape == right.shape
             and torch.isfinite(left).all().item() and torch.isfinite(right).all().item(), "CPU_FINITE_ADAMW_MOMENTS")
    need(result == receipt["checkpoint"], "INDEPENDENT_NATIVE_CP11_LOGICAL_REHASH")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--pair-result-sha", required=True)
    args = parser.parse_args()
    job, index = (os.environ.get(key, "") for key in ("SLURM_JOB_ID", "SLURM_STEP_ID"))
    step = job + "." + index
    need(job == "1103606" and index.isdecimal() and not os.environ.get("SLURM_STEP_GPUS")
         and all(os.environ.get(key) == "" for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
         and re.fullmatch(r"[0-9a-f]{32}", args.request)
         and re.search(rf"/job_{job}(?:\.scope)?/step_{index}(?:\.scope)?(?:/|$)",
                       Path("/proc/self/cgroup").read_text(), re.MULTILINE), "EXACT_FRESH_ZERO_GRES_CPU_SCOPE")
    root = Path("/readback")
    readonly(root)
    raw = (root / "pair-result.json").read_bytes()
    need(0 < len(raw) <= 64 << 10 and sha256(raw).hexdigest() == args.pair_result_sha, "EXACT_AUTHENTICATED_GPU_RESULT")
    result = json.loads(raw)
    arms = result["arms"]
    need(result["request"] == args.request and result["step"] != step and result["planned_updates"] == 2
         and set(arms) <= set(RATES), "EXACT_NEW_CPU_READER_REQUEST")
    torch, backend = backend_runtime()
    torch.set_num_threads(4)
    need(not torch.cuda.is_initialized() and torch.cuda.device_count() == 0, "ZERO_GPU_VISIBLE")
    states = {}
    for name, receipt in arms.items():
        need(receipt["arm"] == name and receipt["request"] == args.request and receipt["gpu_step"] == result["step"],
             "EXACT_CPU_READER_ARM_BINDING")
        states[name] = inspect(backend, torch, root / name / "train/checkpoint-11.pt", receipt)
    if set(arms) == set(RATES) and not result["failures"]:
        readonly(REFERENCE)
        recomputed = pair(arms, reference_helper().reference(REFERENCE)["steps"][10])
        need(all(result[key] == value for key, value in recomputed.items()), "EXACT_INDEPENDENT_PAIR_VERDICT")
    print(json.dumps(dict(request=args.request, step=step, original_GPU_step=result["step"],
          planned_updates=2, independent_CP11_verified=len(states), checkpoints=states,
          scientific_pass=bool(result["qualified"] and len(states) == 2), zero_GRES=True,
          CPU_native_application=False, device_RNG_applied=False, native_optimizer_updates=0,
          pair_result_SHA256=args.pair_result_sha), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
