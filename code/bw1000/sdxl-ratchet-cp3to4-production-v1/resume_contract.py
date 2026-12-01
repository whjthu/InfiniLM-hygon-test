"""Bind the native four-file CP1 and seal two witnessed continuation updates."""
from hashlib import sha256
import json
import os
from pathlib import Path

import cp4_contract as cp4
from sdxl_cc0_witness import require


SOURCE = Path("/original-state/checkpoint-1")
EXPECTED = {"optimizer.bin", "pytorch_lora_weights.safetensors", "random_states_0.pkl", "scheduler.bin"}
TARGET_VIEWS = {"view-00-rgb.png", "view-01-rgb.png"}


def files(root):
    require(root.resolve(strict=True) == root
            and {path.name for path in root.iterdir()} == EXPECTED, "EXACT_NATIVE_CHECKPOINT_MEMBERS")
    result = {}
    for name in sorted(EXPECTED):
        path = root / name
        require(path.is_file() and not path.is_symlink() and path.resolve(strict=True) == path,
                "EXACT_REGULAR_CHECKPOINT_MEMBER")
        before = path.stat()
        require(0 < before.st_size <= 64 << 20, "BOUNDED_NATIVE_CHECKPOINT_MEMBER")
        digest = sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        after = path.stat()
        require(all(getattr(before, key) == getattr(after, key)
                    for key in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")),
                "CHECKPOINT_MEMBER_CHANGED_DURING_READ")
        result[name] = {"bytes": before.st_size, "SHA256": digest.hexdigest()}
    return result


def bind():
    cp4.binding()
    return cp4.SOURCE


def seal(root, native_metrics, adapter_identity):
    initial = json.loads((root / "cp3-restore.json").read_bytes())
    record = json.loads((root / "adamw-4.json").read_bytes())
    forward = json.loads((root / "first-input-before-vae.json").read_bytes())
    save = json.loads((root / "cp4-before-save.json").read_bytes())
    require(record["global_step"] == forward["target_step"] == save["global_step"] == 4
            and record["before_SHA256"] == initial["adapter_SHA256"]
            and record["after_SHA256"] != record["before_SHA256"] and record["changed_tensors"] > 0
            and record["skipped"] is False and record["applied_lr"] == 1e-4
            and record["planned_scheduler_steps"] == 25 and native_metrics["steps"] == 1
            and forward["projection"]["role"] == record["consumed_role"] == cp4.ROLE
            and save["accelerator_step"] == 1
            and {item.name for item in root.glob("checkpoint-*")} == {"checkpoint-4"},
            "EXACT_SINGLE_NATIVE_ADAMW_STEP4_AND_CHECKPOINT")
    cp = root / "checkpoint-4"
    name = "pytorch_lora_weights.safetensors"
    require(adapter_identity(cp / name) == adapter_identity(root / name), "EXACT_CP4_AND_FINAL_NATIVE_ADAPTER")
    return dict(actual_optimizer_updates=1, planned_updates=1, nominal_steps=25, restore=initial,
                first_input=forward, before_save=save, updates=[record], checkpoint_members={"4": files(cp)},
                historical_GPU_trajectory_equivalence=False, full_schedule_complete=False, formal_domain_credit=0)
