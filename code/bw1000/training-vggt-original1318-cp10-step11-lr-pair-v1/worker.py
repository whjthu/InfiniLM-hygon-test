"""Run two exact native VGGT CP10→11 arms inside one qualified one-DCU step."""
import argparse
import ctypes
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

from experiment import BACKEND, BUNDLE, CP10, CP10_BOUNDARY, CP10_BYTES, RATES, instrument, need, pair, project, row_gate


REFERENCE = Path("/reference")
DATA = Path("/pilot/data")
FRAME = Path("/pilot/framework/generation/src")
SOURCE = FRAME / "gencuda/backends/vggt_training.py"
WEIGHTS = Path("/weights")
UPSTREAM = Path("/vggt-source")
CP = REFERENCE / "train/checkpoint-10.pt"
TORCH_DIST = "2.10.0+das.opt1.dtk2604.2606161421.g91a580"
GPU_STEP = re.compile(r"1103606\.[0-9]+")
REFERENCE_HELPER = "35c1c5f3aecbe42cd975780081bace60f9eda0ceed6e169d468c71d733f272b3"


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def readonly(path):
    need(path.resolve(strict=True) == path and os.statvfs(path).f_flag & os.ST_RDONLY,
         "EXACT_CANONICAL_READONLY_MOUNT")


def backend_runtime():
    import torch
    from gencuda.backends import vggt_training

    readonly(SOURCE)
    need(Path(vggt_training.__file__) == SOURCE and sha256(SOURCE.read_bytes()).hexdigest() == BACKEND
         and importlib.metadata.version("torch") == TORCH_DIST and torch.version.hip == "6.3.26113",
         "EXACT_3493_NATIVE_PROVIDER")
    return torch, vggt_training


def placement(args):
    readonly(args.placement)
    raw = args.placement.read_bytes()
    need(0 < len(raw) <= 16384 and sha256(raw).hexdigest() == args.placement_sha, "EXACT_ONE_CARD_OWNER_GATE")
    grant = json.loads(raw)
    need(set(grant) == {"request", "step", "node", "parent", "boot", "pci", "roster", "epoch", "deadline"}
         and grant["request"] == args.request and re.fullmatch("[0-9a-f]{32}", args.request)
         and args.request not in {"534f7252409b485b96b2eac727ef0382", "d7ff76e21b8248efbc8b0a9830c8344c"}
         and args.output.is_absolute() and args.output == Path("/output") / ("vggt-cp10-step11-" + args.request)
         and 0 < grant["deadline"] - grant["epoch"] <= 1800 and grant["epoch"] <= time.time() < grant["deadline"] - 30,
         "EXACT_NEW_REQUEST_EPOCH_AND_DURABLE_SCOPE")
    job, index = (os.environ.get(key, "") for key in ("SLURM_JOB_ID", "SLURM_STEP_ID"))
    step = job + "." + index
    node = socket.gethostname().split(".")[0]
    need(node == grant["node"] and node != "f13r4n09" and re.fullmatch(r"f\d{2}r\d+n\d{2}", node)
         and job == grant["parent"] == "1103606" and step == grant["step"] and GPU_STEP.fullmatch(step)
         and step not in {"1103606.1318", "1103606.3493", "1103606.1646"}
         and grant["boot"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
         and os.environ.get("SLURM_STEP_GPUS", "").isdigit()
         and re.search(rf"/job_{job}(?:\.scope)?/step_{index}(?:\.scope)?(?:/|$)",
                       Path("/proc/self/cgroup").read_text(), re.MULTILINE), "EXACT_ACTIVE_GPU_NODE_CGROUP")
    need(len(set(grant["roster"])) == len(grant["roster"]) == 8 and grant["roster"] == sorted(grant["roster"])
         and grant["pci"] in grant["roster"], "EXACT_EIGHT_DEVICE_OWNER_ROSTER")
    hip = ctypes.CDLL("libamdhip64.so")
    count = ctypes.c_int()
    bus = ctypes.create_string_buffer(32)
    need(hip.hipGetDeviceCount(ctypes.byref(count)) == 0 and count.value == 1
         and hip.hipDeviceGetPCIBusId(bus, len(bus), 0) == 0, "EXACT_ONE_VISIBLE_NATIVE_HIP")
    bdf = bus.value.decode().lower()
    bdf = "0000:" + bdf if len(bdf) == 7 else bdf
    need(re.fullmatch(r"[a-f0-9]{4,8}:[a-f0-9]{2}:[a-f0-9]{2}\.[0-7]", bdf)
         and bdf == grant["pci"], "EXACT_ASSIGNED_PHYSICAL_PCI")
    return grant


def original_inputs():
    for path in (REFERENCE, CP, DATA, FRAME, WEIGHTS, UPSTREAM, Path("/step11-source")):
        readonly(path)
    helpers = reference_helper()

    record = helpers.reference(REFERENCE)
    need(helpers.pinned(CP, CP10, CP10_BYTES, CP10_BYTES, stream=True) == CP10, "EXACT_ORIGINAL_1318_CP10")
    return record


def reference_helper():
    path = Path("/step11-source/resume_bindings.py")
    readonly(path)
    need(sha256(path.read_bytes()).hexdigest() == REFERENCE_HELPER, "EXACT_3493_ORIGINAL_REFERENCE_READER")
    import resume_bindings

    need(Path(resume_bindings.__file__) == path, "EXACT_IMPORTED_ORIGINAL_REFERENCE_READER")
    return resume_bindings


def run_arm(args, grant):
    original = original_inputs()
    torch, backend = backend_runtime()
    need(torch.cuda.device_count() == 1, "EXACT_PYTORCH_ONE_DEVICE")
    from gencuda import domain_overlay
    pinned = reference_helper().pinned

    domain_overlay.verify_bundle(DATA, BUNDLE)
    cfg = dict(domain_overlay.SETTINGS, dataset_root=str(DATA), annotation_root=str(DATA),
               dataset_manifest=str(DATA / "bundle.json"), dataset_sha=BUNDLE, resume_from_checkpoint=str(CP))
    domain_overlay.check_config(cfg)
    need(original["epoch"] < grant["epoch"], "NEW_EPOCH_AFTER_ORIGINAL")
    restored = []

    def observe_restore(payload, checked, step, planned, wire_sha, optimizer, head):
        need((step, planned, wire_sha) == (10, 25, CP10) and not restored
             and checked["metadata"]["contract"]["identity"] == original["checkpoint_identity"],
             "EXACT_3493_NATIVE_RESTORE_BEFORE_INTERVENTION")
        state = project(backend, payload, 10)
        need(state["full_boundary_SHA256"] == CP10_BOUNDARY and state["next_batch_cursor"] == 2,
             "EXACT_PHYSICAL_CP10_LOGICAL_BOUNDARY")
        restored.append(state)

    entered = []

    def update(torch, optimizer, head, batch, step):
        from experiment import apply_adamw

        need(step == 11 and len(restored) == 1 and not entered, "EXACT_ONE_RESTORED_STEP11_CALL")
        entered.append(step)
        before = backend._module_sha(head)
        operand = backend._vggt_batch_content_sha256([batch])
        lr = apply_adamw(torch, optimizer, RATES[args.arm])
        return dict(applied_lr=lr, optimizer_returned=True, input_SHA256=operand,
                    head_before_SHA256=before, head_after_SHA256=backend._module_sha(head))

    raw = SOURCE.read_bytes()
    delta = instrument(raw)
    # Retain the actual read-only provider as the identity seen by the original native restore.
    patched = dict(vars(backend), _step11_restored=observe_restore, _step11_adamw=update)
    exec(compile(delta, "<reviewed-vggt-step11-execution-delta>", "exec"), patched)
    root = args.output / args.arm
    root.mkdir(mode=0o700)
    result = patched["run_vggt_training"](WEIGHTS, cfg, root / "train", UPSTREAM)
    m, checks = result["metrics"], result["checks"]
    need(entered == [11] and m["executed_optimizer_steps"] == m["measurement_steps"] == 1
         and m["global_optimizer_step"] == 11 and m["completed_global_step_before_resume"] == 10
         and m["warmup_steps"] == 5 and m["steps"] == 20 and m["checkpoint_identity"] == original["checkpoint_identity"]
         and m["resume_source_sha256"] == CP10 and m["formal_CO3D_eligible"] is False
         and all(checks[key] is True for key in ("camera_head_weights_changed", "frozen_aggregator_unchanged",
                 "main_forward_device", "nonzero_finite_camera_head_gradients", "resume_boundary")),
         "EXACT_NATIVE_RESULT_AND_FROZEN_AGGREGATOR")
    rows = [json.loads(line) for line in (root / "train/steps.ndjson").read_bytes().splitlines()]
    row, = rows
    row_gate(row, args.arm)
    need(row["head_before_SHA256"] == m["camera_head_sha_before"]
         and row["head_after_SHA256"] == m["camera_head_sha_after"], "EXACT_LIVE_HEAD_UPDATE_WITNESS")
    cp11 = root / "train/checkpoint-11.pt"
    wire = pinned(cp11, cap=3 << 30, stream=True)
    state = project(backend, torch.load(cp11, map_location="cpu", weights_only=False), 11)
    need(wire == m["checkpoint_final_sha256"] == pinned(cp11, cap=3 << 30, stream=True),
         "EXACT_ACTUAL_CP11_BYTES")
    ticks = int(Path("/proc/self/stat").read_text().rsplit(") ", 1)[1].split()[19])
    write(root / "receipt.json", dict(arm=args.arm, request=args.request, gpu_step=grant["step"], assigned_PCI=grant["pci"],
          process={"pid": os.getpid(), "startticks": ticks}, row=row, restored=restored[0], checkpoint=state,
          cp11_SHA256=wire, cp11_bytes=cp11.stat().st_size, runtime_delta_SHA256=sha256(delta).hexdigest()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-source", type=Path)
    parser.add_argument("--arm", choices=("pair", *RATES))
    parser.add_argument("--request")
    parser.add_argument("--placement", type=Path)
    parser.add_argument("--placement-sha")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.verify_source:
        raw = instrument(args.verify_source.read_bytes())
        compile(raw, "<step11-source>", "exec")
        print(json.dumps({"qualified_source_only": True, "delta_SHA256": sha256(raw).hexdigest()}))
        return 0
    need(all((args.arm, args.request, args.placement, args.placement_sha, args.output)), "EXACT_REQUIRED_OWNER_ARGUMENTS")
    grant = placement(args)
    if args.arm != "pair":
        run_arm(args, grant)
        return 0
    args.output.mkdir(mode=0o700)
    write(args.output / "intent.json", dict(request=args.request, step=grant["step"], planned_updates=2))
    flags = ["--request", args.request, "--placement", str(args.placement), "--placement-sha", args.placement_sha,
             "--output", str(args.output)]
    arms, failures = {}, {}
    for arm in RATES:
        remaining = grant["deadline"] - time.time() - 30
        if remaining <= 0:
            failures[arm] = {"type": "BudgetExhausted"}
            continue
        try:
            subprocess.run([sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--arm", arm, *flags],
                           check=True, timeout=remaining)
            arms[arm] = json.loads((args.output / arm / "receipt.json").read_bytes())
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            failures[arm] = {"type": type(error).__name__}
    verdict = dict(planned_updates=2, actual_updates=None, complete_update_witnesses=len(arms), qualified=False)
    try:
        if not failures:
            verdict = pair(arms, reference_helper().reference(REFERENCE)["steps"][10])
    except (ValueError, KeyError, TypeError, OSError) as error:
        failures["comparison"] = {"type": type(error).__name__, "message_SHA256": sha256(str(error).encode()).hexdigest()}
    write(args.output / "pair-result.json", dict(request=args.request, step=grant["step"], failures=failures,
          arms=arms, **verdict))
    return 0 if verdict["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
