"""Run the already-qualified production checkpoint reader in a fresh CPU step."""
import argparse
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import re
import signal
import socket
import sys

from contract import ANCILLARY, CORE, CP, NEW, PARENT, RUN, SCOPE, doc, historical, inspect, need, pinned, wire


def checkpoint_open_denied(path):
    if re.match(r"^/dev/(?:kfd|dri)(?:/|$)", path):
        return True
    if not re.search(r"\.(safetensors|pt|pth|bin)(?:$|/)", path, flags=re.I):
        return False
    return path not in {str(CP / name) for name in CORE | ANCILLARY}


def context(node):
    index = os.environ.get("SLURM_STEP_ID", "")
    need(os.environ.get("SLURM_JOB_ID") == PARENT and node == "f13r1n05" and index.isdecimal()
         and socket.gethostname().split(".")[0] == node and
         os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)") and
         os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0") and
         all(os.environ.get(k) == "-1" for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
         and re.search(rf"/job_{PARENT}(?:\.scope)?/step_{index}(?:\.scope)?(?:/|$)",
                       Path("/proc/self/cgroup").read_text(), re.MULTILINE),
         "EXACT_NUMBERED_MASKED_ZERO_GRES_CP3_READER")
    return PARENT + "." + index


def optimizer_and_schedule(torch, optimizer, scheduler):
    group, = optimizer["param_groups"]
    slots = optimizer["state"]
    need(len(group["params"]) == len(slots) == 372 and set(group["params"]) == set(slots)
         and all(torch.is_tensor(item["step"]) and item["step"].device.type == "cpu"
                 and item["step"].numel() == 1 and item["step"].item() == 3 for item in slots.values()),
         "EXACT_ACTIVE_372_ADAMW_SLOTS_AT_STEP3")
    import math
    need(scheduler["last_epoch"] == 3 and scheduler["_step_count"] == 4 and scheduler["base_lrs"] == [1e-4]
         and group["initial_lr"] == 1e-4 and scheduler["_last_lr"] == [group["lr"]]
         and math.isclose(group["lr"], 6e-5, rel_tol=1e-15, abs_tol=0),
         "EXACT_NATIVE_CP3_SCHEDULER_AFTER_INTERVENTION")
    return dict(adamw_slots=372, optimizer_counter=3, scheduler_last_epoch=3,
                scheduler_step_count=4, saved_next_lr=group["lr"])


def rng_payload(torch, value, fingerprint, wanted):
    need(set(value) == {"python", "numpy", "cpu", "cuda"}
         and isinstance(value["python"], tuple) and isinstance(value["numpy"], tuple)
         and len(value["python"]) == 3 and len(value["numpy"]) == 5, "EXACT_NATIVE_RNG_PAYLOAD_KEYS")
    sizes = []
    stored = value["cuda"]
    devices = [stored] if torch.is_tensor(stored) else stored
    need(isinstance(devices, (list, tuple)) and 1 <= len(devices) <= 8, "EXACT_STORED_DEVICE_RNGS")
    for tensor in (value["cpu"], *devices):
        need(torch.is_tensor(tensor) and tensor.device.type == "cpu" and tensor.dtype == torch.uint8
             and tensor.ndim == 1 and 0 < tensor.numel() <= 1 << 20, "EXACT_STORED_CPU_AND_DEVICE_RNG_BYTES")
        sizes.append(tensor.numel())
    actual = fingerprint(value)
    need(actual == wanted, "EXACT_SAME_NATIVE_RNG_FINGERPRINT_FROM_ORIGINAL_PAYLOAD")
    return dict(SHA256=actual["SHA256"], cpu_state_bytes=sizes[0], saved_device_state_bytes=sizes[1:],
                device_container="single_tensor" if torch.is_tensor(stored) else "device_sequence",
                matched_live_at_save=None, applied_to_device=False)


def protected_import(expected):
    framework = RUN / "framework"
    sys.path.insert(0, str(framework))
    def audit(event, values):
        if event == "open" and values and isinstance(values[0], (str, bytes)):
            if checkpoint_open_denied(os.fsdecode(values[0])):
                raise PermissionError("NO_MODEL_WEIGHT_OR_DEVICE_FILE_ACCESS")
        if event == "socket.connect" and getattr(values[0], "family", None) in (socket.AF_INET, socket.AF_INET6):
            raise PermissionError("NO_NETWORK_DURING_ORIGINAL_CHECKPOINT_OPEN")

    sys.addaudithook(audit)
    import torch
    need(not torch.cuda.is_initialized(), "NO_DEVICE_INITIALIZED_BEFORE_CP3_OPEN")

    def deny(*_args, **_kwargs):
        raise PermissionError("NO_GPU_INITIALIZATION_DURING_INDEPENDENT_READER")

    torch.cuda._lazy_init = deny
    from vlm.runtime import resume_witness
    for name, stamp in expected.items():
        module = name.removesuffix(".py").replace("/", ".")
        actual = sys.modules[module]
        path = framework / name
        need(Path(actual.__file__) == path, "EXACT_ACTUAL_PRODUCTION_READER_MODULE")
        pinned(path, 2 << 20, stamp, ro=True)
    torch.serialization.clear_safe_globals()
    return torch, resume_witness


def readback(args):
    step = context(args.node)
    need(NEW.fullmatch(args.request) and args.request != SCOPE, "EXACT_NEW_INDEPENDENT_READ_REQUEST")
    expected = doc(args.inventory, args.inventory_sha, ro=True)
    archive = historical(args.archive, ro=True)
    need(args.run == RUN and os.statvfs(RUN).f_flag & os.ST_RDONLY and inspect(archive, ro=True) == expected,
         "EXACT_AUTHENTICATED_17_ORIGINAL_FILES_AND_RANK_CLOSURE")
    torch, witness = protected_import(expected["framework_provider"])
    files = expected["files"]
    data = witness.pinned_checkpoint(CP, {n: files[n] for n in CORE}, 8)
    need(data["state"]["global_step"] == 3 and data["state"]["max_steps"] == 25
         and data["state"]["epoch"] == 3 / 25 and set(data["RNG"]) == set(range(8))
         and all(data[k] == expected["rank_state"][k] for k in ("adapter", "optimizer", "scheduler")),
         "EXACT_CP3_DATA_AND_EIGHT_AT_UPDATE_STATES")

    def load(name):
        _, raw = pinned(CP / name, 256 << 20, files[name], keep=True, ro=True)
        with witness.safe_globals():
            return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)

    boundary = optimizer_and_schedule(torch, load("optimizer.pt"), load("scheduler.pt"))
    rng = [dict(rank=i, **rng_payload(torch, load(f"rng_state_{i}.pth"), witness.rng_fingerprint, data["RNG"][i]))
           for i in range(8)]
    need(not torch.cuda.is_initialized() and all(pinned(CP / name, 256 << 20, stamp, ro=True)[0] == stamp
             for name, stamp in files.items()), "EXACT_STABLE_CPU_ONLY_CP3_AFTER_REOPEN")
    return dict(request=args.request, original_scope=SCOPE, actual_step=step, passed=True,
                source_GPU="1103606.6329", source_GPU_status="FAILED 1:0", source_post="1103606.6330",
                inventory_SHA256=args.inventory_sha, original_producer_inventory=expected["original_producer_inventory"],
                CP3_verified_files=17, rank_training_state_matches=8, boundary=boundary, RNG_payloads=rng,
                independent_save_time_RNG_match=None, actual_DCU=0, optimizer_updates=0, model_loaded=False,
                runtime_root=RUN.name, training_acceptance_changed=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "inventory", "run"):
        ap.add_argument("--" + key, type=Path, required=True)
    for key in ("request", "node", "inventory-sha"):
        ap.add_argument("--" + key, required=True)

    def expire(*_):
        raise TimeoutError("BOUNDED_MINICPM_CP3_READ")

    args = ap.parse_args()
    signal.signal(signal.SIGALRM, expire)
    signal.alarm(150)
    with redirect_stdout(sys.stderr):
        result = readback(args)
    print("MINICPM_6329_CP3_CPU " + wire(result).decode(), end="", flush=True)
