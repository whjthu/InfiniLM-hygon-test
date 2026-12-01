"""Independently inventory and CPU-open the already-written .6542 CP4."""
import argparse
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import stat
import sys
from contextlib import redirect_stdout
from types import ModuleType

from future_gate import ORIGINAL, bounded_result


R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014/results")
REQUEST = "9c0243d5cce74f068b9b6eaa31572267"
RUN = R / ("training-minicpm-off-order2-miopen-" + REQUEST[:12])
CONTROL = R / "training-minicpm-off-order2-miopen-5be85fdaad2d"
RANK_PATH = "resumed/train/minicpm-usgs-witness"
CP = RUN / "resumed/train/checkpoint-4"
SOURCE_STAGE = "dd470920cb7094bbdab75123c092382ad4452c824583aef9df933c4662a38806"
SCOPE_SHA = "23a2e78fd58d0bf34ceb6c1196ec912dd9824f2263da93c43ef452df2ab26ee8"
PINS = "0bef92231b1768cdb05e75c591eb8f5d986f20c57fdba67efd6b966fc8c4095a"
CP3_CONTRACT = "496c328dc9b68f096e4c1a4bf02899cde7aeb8b7b143b822c2e3f80ced626774"
READBACK_SOURCES = {
    "accounting": "cc8c9277731e36899ac0b1d8decd84a6ca730e63c504ae1f6957715d5b64d87a",
    "update": "8e1ea78c7f5b65c348f0c9b613b53cde44ac69ec146299df8aa14e566e61912d",
    "rank": "f3ee972857d0d0f396bf0255d5263ae915eaafd71f48232b3a7bf7b2fa39fb49",
}
SOURCE_CHECKS = {"vlm/runtime/resume_witness.py", "vlm/runtime/resume_cursor.py",
                 "vlm/runtime/first_update_audit.py", "vlm/runtime/first_update_capture.py"}
CORE = {"trainer_state.json", "args.json", "adapter_config.json", "adapter_model.safetensors",
        "optimizer.pt", "scheduler.pt", *(f"rng_state_{rank}.pth" for rank in range(8))}
OTHER = {"README.md", "additional_config.json", "training_args.bin"}
MAX_MEMBER = 256 << 20
HEX = re.compile(r"[a-f0-9]{64}")


def need(ok, error):
    if not ok:
        raise ValueError(error)


def wire(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def write_new(path, record):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        stream.write(wire(record))
        stream.flush()
        os.fsync(stream.fileno())


def contract(path):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == CP3_CONTRACT, "EXACT_6355_SAME_FD_PIN_READER")
    module = ModuleType("qualified_6355_pin_reader")
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), vars(module))
    return module


def authenticate(paths, read, readonly):
    evidence = {}
    for family, path in paths.items():
        value = read(path, READBACK_SOURCES[family], ro=readonly)
        need(value["remote_outcome"] == "RESPONSE_OBSERVED" and value["authority_verified"] is True
             and value["rc"] == 0 and value["response"]["request"] == value["request"],
             "EXACT_AUTHENTICATED_ORIGINAL_6542_READBACK")
        evidence[family] = value["response"]
    account, update, rank = (evidence[key] for key in ("accounting", "update", "rank"))
    expected = (("1103606.6541", "pre", "COMPLETED", "0:0", "0"),
                ("1103606.6542", "gpu", "FAILED", "1:0", "125"),
                ("1103606.6543", "post", "COMPLETED", "0:0", "0"))
    need(account["scope"] == REQUEST and len(account["accounting"]) == len(expected),
         "EXACT_ORIGINAL_ACCOUNTING_SUMMARY")
    for row, (step, role, state, rc, elapsed) in zip(account["accounting"], expected, strict=True):
        need(len(row) == 9 and row[:5] == [step, RUN.name + "-" + role, state, rc, elapsed]
             and row[5] == "f13r1n19" and row[7] <= row[8], "EXACT_FAILED_ORIGINAL_AND_CLEAN_POST")
    need(account["accounting"][0][8] <= account["accounting"][1][7]
         <= account["accounting"][1][8] <= account["accounting"][2][7]
         and update["clean_post"] is True and rank["stage_worker_sha"] == ORIGINAL
         and [row["rank"] for row in rank["ranks"]] == list(range(8))
         and [row["rank"] for row in update["rank_result_projection"]] == list(range(8))
         and set(update["checkpoint_members_stat"]) == CORE | OTHER,
         "EXACT_INDEPENDENT_ORIGINAL_CHAIN_AND_FULL_DENOMINATOR")
    return evidence


def source_rank(read, pins, rank, live, ro):
    proof = pins[rank]
    path = CONTROL / RANK_PATH / f"rank-{rank:02d}/result.json"
    historical = read(path, proof["original_result"], 256 << 10, ro=ro)
    expected = historical["inputs"][4:8]
    tag = sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
    need(historical["rank"] == rank == proof["rank"] and historical["world_size"] == 8
         and any(row["global_step"] == 4 for row in historical["steps"])
         and tag == proof["step4_4inputs_metadata_sha"] and len(expected) == len(live) == 4,
         "EXACT_ORIGINAL_5746_RANK4_DIGEST")
    for index, (reference, actual) in enumerate(zip(expected, live, strict=True), 1):
        need(set(actual) == {"full_input", "global_step", "ordinal", "runtime_cursor", "tokens"}
             and actual["ordinal"] == index and reference["ordinal"] == index + 4
             and actual["global_step"] == 3 and actual["runtime_cursor"]["micro_in_update"] == index
             and actual["runtime_cursor"]["actual_accumulation_group_size"] == 4
             and actual | {"ordinal": index + 4} == reference, "EXACT_RANK4_INPUTS_BEFORE_ACTUAL_FORWARD")


def verify_update(before, update, original):
    after = update["after"]
    keys = {"SHA256", "finite", "tensors"}
    need(type(after) is dict and keys <= after.keys()
         and type(original["return_after_pin"]) is dict and original["return_after_pin"].keys() == keys,
         "EXACT_ACTUAL_RANK_ADAMW_UPDATE")
    projected = {key: after[key] for key in keys}
    need(before["step"] == update["step"] == 4 and before["lr"] == [6e-5]
         and update["applied_lr"] == 6e-5 and update["slots_advanced"] == 372
         and projected == original["return_after_pin"]
         and after["finite"] is before["before"]["finite"] is True
         and after["SHA256"] != before["before"]["SHA256"]
         and update["delta"] == original["actual_update"]["delta"]
         and update["delta"]["changed_elements"] == 10822411 and update["delta"]["changed_tensors"] == 372,
         "EXACT_ACTUAL_RANK_ADAMW_UPDATE")


def inspect(evidence, provider, ro=False):
    read, pinned = provider.doc, provider.pinned
    account, archived = evidence["accounting"], evidence["update"]
    files = account["file_pins"]
    caps = {name: read(RUN / name, files[name]["SHA256"], 256 << 10, ro=ro) for name in
            ("training-intent.json", "training-outcome.json", "worker-assigned.json", "worker-outcome.json",
             "before.json", "after.json")}
    owner, worker, before, after = (caps[key] for key in ("training-outcome.json", "worker-outcome.json",
                                                          "before.json", "after.json"))
    arm, = worker["arms"]
    need(all(data["request"] == REQUEST for data in caps.values())
         and owner["completed"] is False and owner["clean_post"] is True and owner["error"] is None
         and worker["passed"] is False and worker["planned_native_forwards"] == 32
         and worker["planned_total_optimizer_updates"] == 1
         and arm["arm"] == "resumed" and arm["rc"] == 0 and arm["passed"] is False
         and arm["cleanup"]["owned_processes_remaining"] == 0
         and caps["worker-assigned.json"]["actual_step"] == "1103606.6542"
         and all(owner["phases"][role]["row"][:7] == account["accounting"][i][:7]
                 for i, role in enumerate(("pre", "gpu", "post")))
         and before["step"] == "1103606.6541" and after["step"] == "1103606.6543"
         and all(before[key] == after[key] for key in ("boot_id", "pci", "pci_to_kfd", "master_port"))
         and len(set(after["pci"])) == 8 and after["full_fd_inventory_performed"] is True
         and after["owned_registry_complete"] is True and after["kfd_holder_count"] == 0
         and after["owned_processes_remaining"] == [], "EXACT_ORIGINAL_OWNER_FAILURE_AND_CLEANUP")
    pinned(RUN / "target-worker/worker.py", 128 << 10, ORIGINAL, ro=ro)
    scope = read(RUN / "off-scope.json", SCOPE_SHA, ro=ro)
    stage = read(RUN / "asset-stage-record.json", SOURCE_STAGE, ro=ro)
    need(scope["request"] == stage["request"] == REQUEST and scope["label"] == RUN.name
         and scope["node"] == "f13r1n19" and scope["parent"] == "1103606"
         and stage["framework"]["files"] == 393, "EXACT_ORIGINAL_SCOPE_AND_RUNTIME_STAGE")
    runtime = {key: stage["framework"]["manifest"][key] for key in ("bytes", "SHA256")}
    manifest = read(RUN / "framework-installed-files.json", runtime, 2 << 20, ro=ro)
    need(len(manifest) == 393 and SOURCE_CHECKS <= set(manifest), "EXACT_SAME_393_FRAMEWORK_AND_READER_MEMBERS")
    actual_source = {name: manifest[name] for name in sorted(SOURCE_CHECKS)}
    for name, stamp in actual_source.items():
        pinned(RUN / "framework" / name, 2 << 20, stamp, ro=ro)
    inputs = read(RUN / "src/STEP4_RANK_PINS.json", PINS, ro=ro)

    ranks, states, rng, common_return = [], [], [], None
    for rank, original in enumerate(archived["rank_result_projection"]):
        folder = RUN / RANK_PATH / f"rank-{rank:02d}"
        result = read(folder / "result.json", original["result_sha"], 4 << 20, ro=ro)
        need(bounded_result(result, rank) and len(result["RNG_loads"]) == 1
             and result["RNG_loads"][0]["global_step"] == 3 and result["RNG_loads"][0]["saved_equal"] is True,
             "EXACT_RANK4_BOUNDED_SUCCESS_WITHOUT_FULL_WINDOW")
        source_rank(read, inputs, rank, result["inputs"], ro)
        before = read(folder / "update-4-intent.json", original["intent_sha"], ro=ro)
        update = read(folder / "update-4-return.json", original["return_sha"], ro=ro)
        verify_update(before, update, original)
        common_return = update if common_return is None else common_return
        need(common_return == update, "EXACT_EIGHT_RANK_ADAMW_RETURN")
        schedule = read(folder / "update-4-scheduler.json", None, ro=ro)
        need(schedule == dict(step=4, last_epoch=4, next_lr=8e-5, nominal_max_steps=25),
             "EXACT_ACTUAL_RANK_SCHEDULER_STEP4")
        rng_pin, rng_raw = pinned(folder / "checkpoint-4-rng.json", 8192, keep=True, ro=ro)
        rng_row = json.loads(rng_raw)
        need(rng_row["rank"] == rank and rng_row["step"] == 4
             and HEX.fullmatch(rng_row["fingerprint"]["SHA256"]), "EXACT_ORIGINAL_RANK4_RNG_SAVE_CALLBACK")
        rng.append(rng_row["fingerprint"])
        state = result["steps"][0]["state"]
        need(set(state) == {"adapter", "optimizer", "scheduler"}
             and all(HEX.fullmatch(value["SHA256"]) for value in state.values()), "EXACT_RANK_NATIVE_TRAIN_STATE")
        states.append(state)
        ranks.append(dict(rank=rank, result_SHA256=original["result_sha"], saved_rng_file=rng_pin))
    need(all(value == states[0] for value in states), "EXACT_RANK4_ALL_STATE_FINGERPRINTS")
    need(CP.resolve(strict=True) == CP and {path.name for path in CP.iterdir()} == CORE | OTHER,
         "EXACT_EXISTING_NATIVE_CP4_17_MEMBERS")
    pins = {name: pinned(CP / name, MAX_MEMBER, ro=ro)[0] for name in sorted(CORE | OTHER)}
    need({name: stamp["bytes"] for name, stamp in pins.items()} == archived["checkpoint_members_stat"],
         "EXACT_ORIGINAL_17_CP4_MEMBER_EXTENTS")
    return dict(schema="minicpm.6542-cp4-salvage-inventory.v1", original_request=REQUEST,
                original_GPU_status="FAILED 1:0", original_post="1103606.6543", original_GPU="1103606.6542",
                scientific_training_acceptance=False, original_owner_completed=False, original_worker_passed=False,
                accounting=account["accounting"], files=pins, rank_evidence=ranks, rank_states=states[0],
                rank_rng_payloads=rng, actual_training_occurrences=32, actual_optimizer_updates=1,
                actual_update=common_return, native_CPU_checkpoint_reopened=False,
                framework_provider=actual_source, replay_allowed=False)


def cpu_context(request, node):
    step = os.environ.get("SLURM_STEP_ID", "")
    need(re.fullmatch(r"[a-f0-9]{32}", request) and request != REQUEST and step.isdecimal() and int(step) > 6543
         and os.environ.get("SLURM_JOB_ID") == "1103606"
         and node == "f13r1n05" and socket.gethostname().split(".")[0] == node and os.geteuid() == 154459
         and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
         and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0", "(null)")
         and all(os.environ.get(name) == "-1" for name in
                 ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
         and re.search(rf"/job_1103606(?:\.scope)?/step_{step}(?:\.scope)?(?:/|$)",
                       Path("/proc/self/cgroup").read_text(), re.M), "EXACT_NEW_NUMBERED_ZERO_GRES_CPU_SALVAGE")
    return "1103606." + step


def cpu_open(request, node, expected, provider, inventory_sha):
    step = cpu_context(request, node)
    framework = RUN / "framework"
    sys.path.insert(0, str(framework))
    models = re.compile(r"\.(?:safetensors|pt|pth|bin)(?:$|/)", re.I)

    def audit(event, values):
        if event == "open" and values and isinstance(values[0], (str, bytes)):
            path = os.fsdecode(values[0])
            if path.startswith(("/dev/kfd", "/dev/dri")) or (models.search(path) and path not in
                                                            {str(CP / name) for name in CORE | OTHER}):
                raise PermissionError("NO_MODEL_OR_DEVICE_FILE_ACCESS_DURING_CP4_CPU_SALVAGE")
        if event == "socket.connect" and getattr(values[0], "family", None) in (socket.AF_INET, socket.AF_INET6):
            raise PermissionError("NO_NETWORK_DURING_CP4_CPU_SALVAGE")

    sys.addaudithook(audit)
    import torch
    need(not torch.cuda.is_initialized(), "NO_PREEXISTING_DEVICE_INITIALIZATION")

    def deny(*_args, **_kwargs):
        raise PermissionError("NO_GPU_STATE_OR_INITIALIZATION_IN_CP4_CPU_SALVAGE")

    torch.cuda._lazy_init = torch.cuda.set_rng_state = torch.cuda.set_rng_state_all = deny
    from vlm.runtime import resume_witness as native
    torch.serialization.clear_safe_globals()
    for name, pin in expected["framework_provider"].items():
        imported = sys.modules[name.removesuffix(".py").replace("/", ".")]
        path = framework / name
        need(Path(imported.__file__) == path, "EXACT_ORIGINAL_IMPORTED_FRAMEWORK")
        provider.pinned(path, 2 << 20, pin, ro=True)
    pins = expected["files"]
    actual = native.pinned_checkpoint(CP, {name: pins[name] for name in CORE}, 8)
    need(actual["state"]["global_step"] == 4 and actual["state"]["max_steps"] == 25
         and actual["state"]["epoch"] == 4 / 25
         and all(actual[key] == expected["rank_states"][key] for key in ("adapter", "optimizer", "scheduler"))
         and [actual["RNG"][rank] for rank in range(8)] == expected["rank_rng_payloads"],
         "EXACT_CPU_REOPEN_MATCHES_ALL_EIGHT_WITNESSES_AND_RNG")

    def load(name):
        _, raw = provider.pinned(CP / name, MAX_MEMBER, pins[name], keep=True, ro=True)
        with native.safe_globals():
            return torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")

    optimizer, schedule = load("optimizer.pt"), load("scheduler.pt")
    group, = optimizer["param_groups"]
    slots = optimizer["state"]
    need(len(group["params"]) == len(slots) == 372 and set(group["params"]) == set(slots)
         and all(set(row) == {"step", "exp_avg", "exp_avg_sq"} and row["step"].device.type == "cpu"
                 and row["step"].item() == 4 and row["exp_avg"].shape == row["exp_avg_sq"].shape
                 and all(value.device.type == "cpu" and bool(torch.isfinite(value).all())
                         for value in (row["exp_avg"], row["exp_avg_sq"])) for row in slots.values())
         and schedule["last_epoch"] == 4 and schedule["_step_count"] == 5
         and group["initial_lr"] == 1e-4 and schedule["base_lrs"] == [1e-4]
         and schedule["_last_lr"] == [group["lr"]] and math.isclose(group["lr"], 8e-5, rel_tol=1e-15, abs_tol=0),
         "EXACT_372_CPU_ADAMW_FINITE_MOMENTS_AND_NEXT_LR")
    for rank in range(8):
        value = load(f"rng_state_{rank}.pth")
        need(set(value) == {"python", "numpy", "cpu", "cuda"} and type(value["python"]) is tuple
             and type(value["numpy"]) is tuple and type(value["cuda"]) in (tuple, list) and len(value["cuda"]) == 8
             and all(t.device.type == "cpu" and t.dtype == torch.uint8 and tuple(t.shape) == shape
                     for t, shape in zip((value["cpu"], *value["cuda"]), [(5056,), *([(16,)] * 8)], strict=True)),
             "EXACT_PERSISTED_CPU_AND_EIGHT_DEVICE_RNG_BYTES_PER_RANK")
    need(not torch.cuda.is_initialized()
         and all(provider.pinned(CP / name, MAX_MEMBER, pin, ro=True)[0] == pin for name, pin in pins.items()),
         "EXACT_ALL_17_STABLE_CP4_MEMBERS_AFTER_CPU_LOAD")
    return dict(request=request, actual_step=step, original_request=REQUEST, original_GPU="1103606.6542",
                original_GPU_status="FAILED 1:0", original_post="1103606.6543", source_inventory_SHA256=inventory_sha,
                native_CPU_checkpoint_reopened=True, CP4_verified_files=17, rank_training_state_matches=8,
                historical_optimizer_updates=1, historical_forwards=32, live_CPU_optimizer_updates=0,
                optimizer_slots=372, optimizer_step=4, applied_historical_lr=6e-5, saved_next_lr=group["lr"],
                saved_rng_matches_save_callback_ranks=8, device_rng_applied=False, actual_DCU=0,
                scientific_training_acceptance=False, original_owner_completed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inspect", "read-cpu"))
    for name in ("accounting", "update", "rank", "contract-source"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--inventory-sha")
    parser.add_argument("--cpu-request")
    parser.add_argument("--node", default="f13r1n05")
    args = parser.parse_args()
    ro = args.mode == "read-cpu"
    if ro:
        cpu_context(args.cpu_request or "", args.node)
    provider = contract(args.contract_source)
    payload = authenticate({key: getattr(args, key) for key in READBACK_SOURCES}, provider.doc, ro)
    if ro:
        def expire(*_):
            raise TimeoutError("BOUNDED_CP4_SALVAGE_CPU_BUDGET")
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(150)
    observed = inspect(payload, provider, ro)
    if ro:
        need(HEX.fullmatch(args.inventory_sha or "") and
             provider.doc(args.inventory, args.inventory_sha, 128 << 10, ro=True) == observed,
             "EXACT_ORIGINAL_INDEPENDENT_CP4_INVENTORY")
        with redirect_stdout(sys.stderr):
            result = cpu_open(args.cpu_request, args.node, observed, provider, args.inventory_sha)
    else:
        need(args.inventory.parent.resolve(strict=True) == args.inventory.parent and not
             (args.inventory == RUN or RUN in args.inventory.parents), "EXCLUSIVE_NEW_INVENTORY_OUTSIDE_ORIGINAL_RUN")
        write_new(args.inventory, observed)
        result = dict(source_only=True, native_CPU_checkpoint_reopened=False, source_GPU_status="FAILED 1:0",
                      original_request=REQUEST, CP4_members=17, source_inventory_SHA256=sha256(wire(observed)).hexdigest())
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
