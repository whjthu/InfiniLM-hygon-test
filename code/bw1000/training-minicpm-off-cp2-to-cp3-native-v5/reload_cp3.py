"""Independently read the exact CP3 adapter and continuation state on CPU."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import socket
import sys

import contract
from cp3_run import audit_run


def run(args):
    root = args.run
    need = contract.need
    need(root.is_absolute() and root.resolve(strict=True) == root and os.statvfs(root).f_flag & os.ST_RDONLY,
         "CP3_INDEPENDENT_READONLY_SCOPE")
    scope = contract.scopes(json.loads(contract.order.read(root / "off-scope.json", args.scope_sha, 8192)))
    step = os.environ.get("SLURM_STEP_ID", "")
    need(root.name == scope["label"] and scope["request"] == args.request and step.isdecimal()
         and socket.gethostname().split(".")[0] == scope["node"] and os.environ.get("SLURM_JOB_ID") == scope["parent"]
         and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
         and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0")
         and all(os.environ.get(k) == "-1" for k in contract.order.MASKS)
         and any(f"/job_{scope['parent']}/step_{step}/" in line + "/"
                 for line in Path("/proc/self/cgroup").read_text().splitlines()), "CP3_INDEPENDENT_EXACT_ZERO_GRES")
    contract.order.assert_no_device_fd()
    sys.path.insert(0, str(root / "target-worker"))
    sys.path.insert(0, str(root / "framework"))
    from worker import file_pin, read
    expected = audit_run(root, args.request, read, file_pin)
    owner = read(root / "training-outcome.json")
    need(owner["request"] == args.request and owner["completed"] is owner["clean_post"] is True,
         "CP3_ORIGINAL_GPU_AND_POST_MUST_BE_COMPLETE")
    result = read(root / "off-cp3.json")
    need(result == expected, "CP3_OWNER_METADATA_MUST_EQUAL_RERUN_READBACK")
    inventory = root / "resumed-checkpoint-3-files.json"
    need(file_pin(inventory) == expected["checkpoint_inventory"] and file_pin(inventory)["SHA256"] == args.inventory_sha,
         "CP3_INDEPENDENT_CHECKPOINT_INVENTORY_PIN")
    raw = read(inventory)
    ckpt = root / "resumed/train/checkpoint-3"
    need(raw["global_step"] == 3 and raw["member_count"] == 14
         and {p.name for p in ckpt.iterdir()} == set(raw["files"]), "CP3_EXACT_FOURTEEN_MEMBERS")
    import torch

    def deny(*_a, **_k):
        raise PermissionError("CP3_GPU_LAZY_INIT_DISABLED")
    torch.cuda._lazy_init = deny
    from vlm.runtime.resume_witness import pinned_checkpoint
    payload = pinned_checkpoint(ckpt, raw["files"], 8)
    need(all(payload[k] == expected[k] for k in ("adapter", "optimizer", "scheduler"))
         and payload["state"]["global_step"] == 3 and payload["state"]["max_steps"] == 25
         and payload["state"]["epoch"] == 3/25 and len(payload["RNG"]) == 8,
         "CP3_READBACK_ADAPTER_OPTIMIZER_SCHEDULER_AND_RNG_EQUAL")
    contract.order.assert_no_device_fd()
    need(not torch.cuda.is_initialized(), "CP3_INDEPENDENT_NO_GPU_INITIALIZATION")
    return dict(request=args.request, actual_step=scope["parent"]+"."+step, actual_GPU=0, model_forward=0,
                optimizer_updates=0, source_GPU=owner["phases"]["gpu"]["row"][0],
                source_post=owner["phases"]["post"]["row"][0], checkpoint_files=14,
                checkpoint_global_step=3, planned_native_horizon=25, named_adapter=payload["adapter"],
                optimizer=payload["optimizer"], scheduler=payload["scheduler"], rng_files_verified=8,
                device_RNG_restored_here=False, original_historical_positions_verified=False, passed=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    for key in ("request", "scope-sha", "inventory-sha"):
        p.add_argument("--" + key, required=True)
    args = p.parse_args()
    contract.need(all(re.fullmatch("[0-9a-f]{64}", text) for text in (args.scope_sha, args.inventory_sha)),
                  "EXACT_CPU_RELOAD_SHA_ARGUMENTS")
    def expire(*unused):
        raise TimeoutError("CP3_INDEPENDENT_180_SECOND_DEADLINE")
    signal.signal(signal.SIGALRM, expire)
    signal.alarm(180)
    try:
        print(json.dumps(run(args), sort_keys=True, allow_nan=False))
    finally:
        signal.alarm(0)
