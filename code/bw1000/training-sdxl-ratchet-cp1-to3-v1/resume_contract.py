"""Bind the native four-file CP1 and seal two witnessed continuation updates."""
from hashlib import sha256
import json
import os
from pathlib import Path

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
    binding = json.loads(Path(__file__).with_name("ORIGINAL-5777.json").read_bytes())
    require(os.statvfs(SOURCE).f_flag & os.ST_RDONLY and files(SOURCE) == binding["files"],
            "EXACT_READONLY_5777_CP1_BYTES")
    return SOURCE


def seal(root, native_metrics, adapter_identity):
    records = [json.loads((root / f"adamw-{step}.json").read_bytes()) for step in (2, 3)]
    forwards = [json.loads((root / f"before-forward-{step}.json").read_bytes()) for step in (2, 3)]
    require([row["global_step"] for row in records] == [2, 3]
            and all(row["changed_tensors"] > 0 and not row["skipped"] and row["applied_lr"] == 1e-4
                    and row["planned_scheduler_steps"] == 25 for row in records)
            and {row["consumed_role"] for row in records} == TARGET_VIEWS
            and [row["role"] for row in forwards] == [row["consumed_role"] for row in records]
            and records[0]["after_SHA256"] == records[1]["before_SHA256"]
            and native_metrics["steps"] == 2,
            "EXACT_TWO_DISTINCT_UNSEEN_TRAINING_VIEWS_AND_UPDATES")
    initial = json.loads((root / "cp1-restore.json").read_bytes())
    require(initial["adapter_SHA256"] == records[0]["before_SHA256"], "WRONG_RESTORED_STEP2_START")
    inventory = {str(step): files(root / f"checkpoint-{step}") for step in (2, 3)}
    member = "pytorch_lora_weights.safetensors"
    require(adapter_identity(root / "checkpoint-3" / member) == adapter_identity(root / member),
            "EXACT_CP3_AND_FINAL_NATIVE_ADAPTER")
    return dict(actual_optimizer_updates=2, planned_updates=2, nominal_steps=25,
                restore=initial, updates=records, checkpoint_members=inventory,
                same_asset_different_training_views=True, full_schedule_complete=False,
                formal_domain_credit=0)
