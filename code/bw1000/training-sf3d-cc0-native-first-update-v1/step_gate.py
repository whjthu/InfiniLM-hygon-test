"""Receipt gates for the native first positive SF3D material-head update."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import time

WEIGHTS = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014/results/training-t11-sf3d-original-weights-v1")
TRAIN = {"bytes": 771, "SHA256": "24616c2bbba4911f44c8e5f08b2690003d15c34a21bfa2d4446b4ed6faf5487d"}
LABELS = "78f14eca01d6b7063de1e306c48792be99377cb3bf7c5ea7d2b1631b30f50c44"
INPUTS = "fa0dcf244f2d51cd15ee1011a2d072f68b6567928f93c5150ff1d9bf6717419d"
PINS = {
    "config.yaml": {"bytes": 2405, "SHA256": "5e880cfec3dec28d4e20afe07bfa1799c8a561f56f0532ebf1b4022ae4ddc8e4"},
    "model.safetensors": {"bytes": 4024289892, "SHA256": "a3416e1cf654e7d4f5e75f116cec2c3f0a14501a77d30c2f6068bbda178de388"},
}
HEX = re.compile("[0-9a-f]{64}")


def require(ok, code):
    if not ok:
        raise ValueError(code)


def read_json(path, expected):
    info = path.lstat()
    require(path.is_absolute() and path.resolve(strict=True) == path and stat.S_ISREG(info.st_mode)
            and 0 < info.st_size <= 32768 and HEX.fullmatch(expected), "BOUNDED_CANONICAL_AUTHORITY")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        raw = stream.read(32769)
        after = os.fstat(stream.fileno())
    key = lambda row: (row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns)
    require(key(info) == key(before) == key(after) == key(path.lstat()) and len(raw) == info.st_size
            and sha256(raw).hexdigest() == expected, "EXACT_AUTHORITY_BYTES")
    return json.loads(raw)


def validate_config(config):
    expected = dict(max_steps=1, warmup_steps=0, checkpoint_steps=[1], learning_rate=0.0001,
                    validate_recovery=False, query_points=2048, seed=20260901,
                    weight_decay=0.0, scalar_loss_weight=0.25, max_grad_norm=1.0)
    require(all(type(config.get(key)) is type(value) and config[key] == value for key, value in expected.items())
            and config.get("resume_from_checkpoint") is None and "sf3d_atlas" not in config,
            "EXACT_NATIVE_SINGLE_POSITIVE_UPDATE_RECIPE")
    surface = config["sf3d_surface"]
    require(set(surface) == {"manifest", "bytes", "SHA256"} and all(surface[k] == v for k, v in TRAIN.items()),
            "EXACT_CC0_TWO_ROW_MANIFEST")
    return surface


def enter(weights, config, output, *, cards):
    validate_config(config)
    data = config.get("sf3d_first_positive")
    require(type(data) is dict and set(data) == {"authority", "authority_SHA256"} and len(cards) == 1,
            "NO_GPU_OR_STAGE_WITHOUT_EXACT_ROOT_APPROVAL_AND_ONE_DEVICE")
    approval = read_json(Path(data["authority"]), data["authority_SHA256"])
    now = time.time()
    require(approval["grant"] == "SF3D_ORIGINAL_WEIGHT_READ_AND_NATIVE_FIRST_UPDATE"
            and re.fullmatch("[0-9a-f]{32}", approval["request"])
            and approval["original_transfer_resolved"] is approval["independent_full_sha_readback"] is True
            and approval["root_GO"] is approval["ordinary_excluded"] is approval["gpu_single_step_authorized"] is True
            and approval["weights"] == str(weights) == str(WEIGHTS) and approval["output"] == str(output)
            and approval["train_manifest_SHA256"] == TRAIN["SHA256"]
            and approval["actual_card"] == cards[0]
            and approval["issued_epoch"] <= now < approval["deadline_epoch"]
            and 0 < approval["deadline_epoch"] - approval["issued_epoch"] <= 1800
            and set(approval["files"]) == set(PINS), "EXACT_FRESH_ROOT_WEIGHT_AND_ONE_STEP_CUSTODY")
    require(weights.is_dir() and weights.resolve(strict=True) == weights, "EXACT_ORIGINAL_WEIGHTS_NOT_STAGED")
    require({item.name for item in weights.iterdir()} == {*PINS, "intent.json", "receipt.json"},
            "EXACT_ORIGINAL_WEIGHT_MEMBERS_AND_COMPLETE_TRANSFER")
    receipt_sha = approval["original_transfer_receipt_SHA256"]
    receipt = read_json(weights / "receipt.json", receipt_sha)
    independent = read_json(Path(approval["independent_readback_receipt"]), approval["independent_readback_receipt_SHA256"])
    require(receipt["state"] == "VERIFIED_ORIGINAL_WEIGHTS" and receipt["GPU_work"] is False and receipt["files"] == PINS
            and independent["independent_file_hashes_match"] is True
            and independent["receipt.json"] == {"SHA256": receipt_sha, "value": receipt}
            and "failure.json" not in independent, "ACTUAL_ORIGINAL_TRANSFER_AND_INDEPENDENT_FULL_SHA_READBACK")
    for name, pin in PINS.items():
        path = weights / name
        info = path.lstat()
        proof = approval["files"][name]
        require(stat.S_ISREG(info.st_mode) and all(proof.get(key) == value for key, value in pin.items())
                and (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns) ==
                (proof["inode"], proof["bytes"], proof["mtime_ns"], proof["ctime_ns"]),
                "EXACT_ORIGINAL_WEIGHT_PRESENT_OR_IDENTITY_CHANGED")
        require(os.statvfs(path).f_flag & os.ST_RDONLY, "EFFECTIVE_WEIGHT_READONLY_BIND")
    return approval


def write_exclusive(path, value):
    body = (json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(body).hexdigest()


def cache_precondition(observer):
    state = observer.state
    require(state["cache_fields_and_labels_validated"] is True and state["completed_objects"] == 2
            and state["loaded_inputs_SHA256"] == INPUTS and state["loaded_labels_SHA256"] == LABELS
            and state["actual_query_points_per_object"] == 2048,
            "ACTUAL_ORIGINAL_NATIVE_CACHE_AND_EXACT_ORDERED_LABELS")
    return state


def validate_before(ordinal, optimizer, torch, named, loss, norm):
    require(ordinal == 1 and type(optimizer) is torch.optim.AdamW and len(named) == 36
            and len({name for name, _ in named}) == 36 and len(optimizer.state) == 0,
            "EXACT_FIRST_NATIVE_36_HEAD_TENSOR_ADAMW")
    groups = [id(param) for group in optimizer.param_groups for param in group["params"]]
    require(len(groups) == 36 and set(groups) == {id(param) for _, param in named}, "EXACT_OPTIMIZER_HEAD_SCOPE")
    rates = [group["lr"] for group in optimizer.param_groups]
    require(rates and all(type(rate) is float and rate == 0.0001 for rate in rates), "ACTUAL_POSITIVE_FROZEN_LR")
    require(math.isfinite(loss) and math.isfinite(norm) and norm > 0, "FINITE_NATIVE_LOSS_AND_NONZERO_PRECLIP_GRAD")
    return rates


def update_return(output, before, after, optimizer, named, progress, loss, norm, lr):
    require(HEX.fullmatch(before) and HEX.fullmatch(after) and before != after, "ACTUAL_MATERIAL_PARAMETER_CHANGE")
    counts = []
    for name, parameter in named:
        state = optimizer.state.get(parameter)
        if state:
            value = state["step"]
            observed = value.item() if hasattr(value, "item") else value
            require(observed == progress[name] == 1, "EXACT_ACTUAL_ADAMW_RETURN_COUNTER")
            counts.append(name)
        else:
            require(progress[name] == 0, "ABSENT_STATE_HAS_NO_OPTIMIZER_UPDATE")
    require(counts, "REAL_OPTIMIZER_RETURN_REQUIRED")
    return write_exclusive(output / "first-positive-update.private.json",
                           dict(actual_native_updates=1, selected_tensors=36, optimizer_state_tensors=len(counts),
                                positive_lr=lr, loss=loss, preclip_gradient_norm=norm,
                                parameter_before_SHA256=before, parameter_after_SHA256=after))


def checkpoint_return(output, checkpoint, checkpoint_sha, step_sha):
    info = checkpoint.lstat()
    require(checkpoint == output / "checkpoint-1.pt" and stat.S_ISREG(info.st_mode)
            and info.st_size > 0 and HEX.fullmatch(checkpoint_sha), "ACTUAL_NATIVE_CP1_ARTIFACT")
    return write_exclusive(output / "first-positive-checkpoint.private.json",
                           dict(actual_optimizer_updates=1, actual_cache_rows=2, checkpoint_name=checkpoint.name,
                                checkpoint_bytes=info.st_size, checkpoint_SHA256=checkpoint_sha,
                                native_update_receipt_SHA256=step_sha, checkpoint_reload_verified=False,
                                formal17=False, delivery_qualified=False))
