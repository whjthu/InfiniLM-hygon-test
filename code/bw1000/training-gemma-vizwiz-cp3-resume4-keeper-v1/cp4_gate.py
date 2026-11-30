"""Exact mounted CP3 binding and target-only Accelerate source admission."""
from hashlib import sha256
import inspect
import os
from pathlib import Path
import re

from freeze_inputs import ARROW_SHA, CHECKPOINT, MEMBERS, OPEN_SHA, ORIGINAL, check_file, need, read

CP3 = Path("/vizwiz-cp3")
BINDING = Path("/vizwiz-resume4-inputs.json")
ACCELERATE = Path("/usr/local/lib/python3.10/dist-packages/accelerate/data_loader.py")
HEX = re.compile("[a-f0-9]{64}")


def binding_shape(value, request=None):
    need(value["schema"] == "vizwiz-native-cp3-resume4-inputs-v1" and
         value["original_request"] == ORIGINAL and value["checkpoint"] == str(CHECKPOINT)
         and value["arrow_SHA256"] == ARROW_SHA and value["original_CP3_reader_stdout_SHA256"] == OPEN_SHA
         and re.fullmatch("[a-f0-9]{32}", value["request"]) and (request is None or value["request"] == request)
         and value["training_READY"] is False and value["nominal_steps"] == 25
         and value["planned_actual_updates"] == 1 and value["skipped_per_rank"] == 12 and value["new_per_rank"] == 4
         and set(value["files"]) == MEMBERS and len(value["first16_by_rank"]) == len(value["expected_rank_state"]) == 8
         and all(len(row) == 16 for row in value["first16_by_rank"]), "EXACT_FROZEN_CP3_RESUME4_EVIDENCE")
    expected = value["files"]
    need(all(type(x["bytes"]) is int and 0 < x["bytes"] <= 256 << 20 and HEX.fullmatch(x["SHA256"])
             for x in expected.values()), "EXACT_17_NATIVE_MEMBER_PINS")
    return value


def mounted(signature, request=None, *, full):
    for path in (CP3, BINDING):
        need(path.resolve(strict=True) == path and os.statvfs(path).f_flag & os.ST_RDONLY,
             "EXACT_READONLY_CP3_AND_RESUME4_BINDING")
    value = binding_shape(read(BINDING, signature, 128 << 10), request)
    need({p.name for p in CP3.iterdir()} == MEMBERS, "EXACT_ORIGINAL_CP3_MOUNT_MEMBER_SET")
    for name, pin in value["files"].items():
        path = CP3 / name
        need(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size == pin["bytes"]
             and os.statvfs(path).f_flag & os.ST_RDONLY, "EXACT_ORIGINAL_CP3_READONLY_FILE_CONTRACT")
        if full:
            check_file(path, 256 << 20, pin)
    return value


def native_accelerate(expected=None):
    import torch
    from accelerate import data_loader
    from accelerate.data_loader import SkipBatchSampler, skip_first_batches

    need(torch.cuda.is_initialized() is False, "NO_GPU_INITIALIZATION_DURING_SKIP_SOURCE_CHECK")
    providers = (Path(data_loader.__file__), Path(inspect.getsourcefile(skip_first_batches)),
                 Path(inspect.getsourcefile(SkipBatchSampler.__iter__)))
    need(all(path == ACCELERATE and path.resolve(strict=True) == path and os.statvfs(path).f_flag & os.ST_RDONLY
             for path in providers), "EXACT_ACTUAL_IMPORTED_ACCELERATE_SKIP_PROVIDER")
    pin, _ = check_file(ACCELERATE, 256 << 10, expected)
    return pin["SHA256"]


def source_accelerate(expected):
    """Pre-import guard for GPU compute; the callback proves actual loaded identity."""
    need(HEX.fullmatch(expected) and ACCELERATE.resolve(strict=True) == ACCELERATE and
         os.statvfs(ACCELERATE).f_flag & os.ST_RDONLY, "EXACT_READONLY_ACCELERATE_SOURCE")
    check_file(ACCELERATE, 256 << 10, expected)
