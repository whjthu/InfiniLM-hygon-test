"""Independently re-open the native CP3 from an owned zero-GRES step."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import socket
import stat
import sys


CORE = {"trainer_state.json", "args.json", "adapter_config.json", "adapter_model.safetensors",
        "optimizer.pt", "scheduler.pt", *(f"rng_state_{rank}.pth" for rank in range(8))}
ANCILLARY = {"README.md", "additional_config.json", "training_args.bin"}
EXPECTED = (0.0, 0.0001, 9.957224306869053e-05)
R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
FRAMEWORK = R / "results/vizwiz-gpu-worker-preflight-4430f687e9fe495e86344586876b966c/framework"


def need(ok, code):
    if not ok:
        raise ValueError(code)


def pinned(path, limit, retain=False):
    before = path.lstat()
    need(path.resolve(strict=True) == path and stat.S_ISREG(before.st_mode)
         and 0 < before.st_size <= limit, "EXACT_CANONICAL_CP3_FILE")
    identity = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    digest, length, parts = sha256(), 0, []
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), "rb") as stream:
        opened = os.fstat(stream.fileno())
        need(os.fstatvfs(stream.fileno()).f_flag & os.ST_RDONLY, "EXACT_READONLY_CP3_PROJECTION")
        while body := stream.read(1 << 20):
            length += len(body)
            need(length <= before.st_size, "EXACT_BOUNDED_CP3_READ")
            digest.update(body)
            if retain:
                parts.append(body)
        closed = os.fstat(stream.fileno())
    need(identity(before) == identity(opened) == identity(closed) == identity(path.lstat())
         and length == before.st_size, "EXACT_STABLE_CP3_FILE")
    return {"bytes": length, "SHA256": digest.hexdigest()}, b"".join(parts)


def read(path, pin=None, limit=4 << 20):
    stamp, raw = pinned(path, limit, True)
    need(pin is None or stamp["SHA256"] == pin, "EXACT_INDEPENDENT_CP3_INPUT_SHA")
    return json.loads(raw), stamp


def finish_join(loaded, rows, reports, request):
    need(loaded["state"]["global_step"] == 3 and loaded["state"]["max_steps"] == 25
         and set(loaded["RNG"]) == set(range(8)) and len(rows) == len(reports) == 8,
         "EXACT_CP3_NATIVE_STATE_AND_EIGHT_RANKS")
    for rank, (saved, result) in enumerate(zip(rows, reports)):
        need(saved["request"] == request and saved["rank"] == result["rank"] == rank
             and saved["global_step"] == 3 and result["saved_checkpoints"] == [3]
             and len(result["inputs"]) == len(result["outputs"]) == 12
             and len(result["steps"]) == 3 and result["changing_steps_with_nonzero_rate"] == [2, 3]
             and [item["global_step"] for item in result["steps"]] == [1, 2, 3]
             and all(item["learning_rates"] and all(rate == lr for rate in item["learning_rates"])
                     for item, lr in zip(result["steps"], EXPECTED))
             and result["steps"][-1]["adapter_after_SHA256"] == saved["adapter"]["SHA256"]
             and result["steps"][-1]["native_scheduler"]["state"] == saved["scheduler"]
             and all(saved[key] == loaded[key] for key in ("adapter", "optimizer", "scheduler"))
             and saved["RNG"] == loaded["RNG"][rank], "EXACT_CP3_ALL_RANK_NATIVE_PAYLOAD_MATCH")


def run(args):
    step = os.environ.get("SLURM_STEP_ID", "")
    need(step.isdecimal() and os.environ.get("SLURM_JOB_ID") == "1103606"
         and socket.gethostname().split(".")[0] == "f13r1n12"
         and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
         and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0")
         and all(os.environ.get(k) == "-1" for k in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"))
         and any(f"/job_1103606/step_{step}/" in row + "/" for row in Path("/proc/self/cgroup").read_text().splitlines()),
         "EXACT_MASKED_NUMBERED_ZERO_GRES_CP3_READER")
    need(re.fullmatch("[a-f0-9]{32}", args.request) is not None and
         args.run == R / "results" / ("training-gemma-vizwiz-native-three-" + args.request),
         "EXACT_ORIGINAL_V5_RUN")
    terminal, _ = read(args.terminal, args.terminal_sha)
    phases = terminal["exact_accounting"]
    need(terminal["request"] == args.request and terminal["GPU_attempted"] is True
         and terminal["native_training_contract_passed"] is True and terminal["independent_post_clear"] is True
         and phases["gpu"][2:4] == phases["post"][2:4] == ["COMPLETED", "0:0"]
         and phases["gpu"][5] == phases["post"][5] == "f13r1n12",
         "EXACT_INDEPENDENT_GPU_AND_CLEAN_POST")
    folder = args.run / "native/train"
    checkpoint = folder / "checkpoint-3"
    members = {path.name for path in checkpoint.iterdir()}
    need(CORE <= members <= CORE | ANCILLARY and
         {path.name for path in folder.glob("checkpoint-*")} == {"checkpoint-3"}, "EXACT_SOLE_NATIVE_CP3_CLOSURE")
    pins = {name: pinned(checkpoint / name, 256 << 20)[0] for name in sorted(members)}
    rows, reports, witness = [], [], []
    for rank in range(8):
        base = folder / "continuous-witness" / f"rank-{rank:02d}"
        row, row_pin = read(base / "checkpoint-3-state.json")
        report, report_pin = read(base / "result.json")
        rows.append(row)
        reports.append(report)
        witness.append({"rank": rank, "native_save": row_pin, "training_result": report_pin})
    sys.path.insert(0, str(FRAMEWORK))
    from vlm.runtime.resume_witness import pinned_checkpoint
    import torch
    need(not torch.cuda.is_initialized(), "EXACT_NO_DEVICE_INIT_BEFORE_CP3_READ")
    def deny():
        raise PermissionError("NO_DEVICE_INIT_DURING_CP3_READ")
    torch.cuda._lazy_init = deny
    torch.serialization.clear_safe_globals()
    need(not torch.serialization.get_safe_globals(), "EXACT_ISOLATED_CPU_DESERIALIZATION")
    loaded = pinned_checkpoint(checkpoint, {name: pins[name] for name in CORE}, 8)
    finish_join(loaded, rows, reports, args.request)
    need(not torch.cuda.is_initialized() and
         all(pinned(checkpoint / name, 256 << 20)[0] == pins[name] for name in sorted(members)),
         "EXACT_UNCHANGED_CP3_AND_NO_DEVICE_INIT")
    return dict(request=args.request, actual_step="1103606." + step, native_DCU=0,
                GPU_step=phases["gpu"][0], post_step=phases["post"][0],
                checkpoint_step=3, files=pins, rank_witness=witness, independent_resume_values=True,
                device_restore_verified=False, actual_optimizer_updates=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--terminal", type=Path, required=True)
    parser.add_argument("--terminal-sha", required=True)
    parser.add_argument("--request", required=True)
    print(json.dumps(run(parser.parse_args()), allow_nan=False, sort_keys=True))
