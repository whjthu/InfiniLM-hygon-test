"""Read-only original identity and independent MiniCPM CP3 inventory."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat


R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
SCOPE = "77cffcb6fdb6445d9dffada6840e587f"
PARENT = "1103606"
ORIGINAL_NODE = "f13r1n19"
RUN = R / "results/training-minicpm-off-order2-miopen-77cffcb6fdb6"
ARCHIVE_SHA = "5e0b0c3806aaf32a14f754f5c0ffb78bfdb1f92caf92ef9ac2adf5914f965470"
OUTCOME_SHA = "6317e07434268872319e629990a0525de5f49c96d38c21ac2f7d6229141d5dac"
WORKER_SHA = "bcd905345fc0e4bbcc192182885ef30293aac9022b82b2307fdf6f832df9f574"
STAGE_SHA = "88917b69f245740ff839e0b20fb03258ac5986ffc31dc1e28c1e375a9b553d48"
SCOPE_SHA = "769e7cac2da9fc85c632cb34e46196ffb9abedd705fd07f813aa6094ff9c4bc1"
FOUR = {"vlm/runtime/resume_witness.py", "vlm/runtime/resume_cursor.py",
        "vlm/runtime/first_update_audit.py", "vlm/runtime/first_update_capture.py"}
CORE = {"trainer_state.json", "args.json", "adapter_config.json", "adapter_model.safetensors",
        "optimizer.pt", "scheduler.pt", *(f"rng_state_{rank}.pth" for rank in range(8))}
ANCILLARY = {"README.md", "additional_config.json", "training_args.bin"}
CP = RUN / "resumed/train/checkpoint-3"
HEX = re.compile("[a-f0-9]{64}")
NEW = re.compile("[a-f0-9]{32}")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def wire(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def pinned(path, limit, expected=None, *, keep=False, ro=False):
    before = path.lstat()
    need(path == path.resolve(strict=True) and stat.S_ISREG(before.st_mode) and 0 < before.st_size <= limit,
         "EXACT_CANONICAL_BOUNDED_FILE")
    identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    h, total, chunks = sha256(), 0, []
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)), "rb") as stream:
        first = os.fstat(stream.fileno())
        need(not ro or os.fstatvfs(stream.fileno()).f_flag & os.ST_RDONLY, "EXACT_READONLY_BOUND_SOURCE_FD")
        for buf in iter(lambda: stream.read(4 << 20), b""):
            total += len(buf)
            need(total <= before.st_size, "EXACT_BOUNDED_FILE_EXTENT")
            h.update(buf)
            if keep:
                chunks.append(buf)
        last = os.fstat(stream.fileno())
    pin = {"bytes": total, "SHA256": h.hexdigest()}
    need(identity(first) == identity(last) and identity(before) == identity(path.lstat())
         and (os.name == "nt" or identity(before) == identity(first)) and total == before.st_size
         and (expected is None or (pin == expected if isinstance(expected, dict) else pin["SHA256"] == expected)),
         "EXACT_STABLE_ORIGINAL_FILE_BYTES")
    return pin, b"".join(chunks)


def doc(path, pin, limit=1 << 20, ro=False):
    return json.loads(pinned(path, limit, pin, keep=True, ro=ro)[1])


def historical(path, *, ro=False):
    value = doc(path, ARCHIVE_SHA, ro=ro)
    need(value["scope"] == SCOPE and value["clean_post_verified"] is True and value["training_acceptance"] is False
         and value["CP3_independent_deserialization_verified"] is False and value["verified_real_optimizer_updates"] == 1
         and value["actual_total_forwards"] == 32 and value["actual_DP_ranks"] == 8
         and value["actual_gpu"][:4] == ["1103606.6329", RUN.name + "-gpu", "FAILED", "1:0"]
         and value["actual_post"][:4] == ["1103606.6330", RUN.name + "-post", "COMPLETED", "0:0"]
         and len(value["rank_terminal_fields"]) == 8, "EXACT_FAILED_GPU_AND_CLEAN_POST_HISTORY")
    return value


def rank_state(rank, value):
    need(value["rank"] == rank and value["world_size"] == 8 and value["completed_global_step"] == 3
         and value["diagnostic_stop_step"] == 3 and value["diagnostic_stop_requested"] is True
         and value["native_resume_window_complete"] is False and value["declared_observation_window_complete"] is True
         and value["saved_checkpoints"] == [3] and len(value["inputs"]) == len(value["outputs"]) == 4
         and len(value["steps"]) == 1 and value["steps"][0]["global_step"] == 3
         and len(value["RNG_loads"]) == 1 and value["RNG_loads"][0]["saved_equal"] is True,
         "EXACT_ORIGINAL_RANK3_FOUR_FORWARDS")
    state = value["steps"][0]["state"]
    need(all(type(state[key]) is dict and HEX.fullmatch(state[key]["SHA256"]) for key in ("adapter", "optimizer", "scheduler")),
         "EXACT_ORIGINAL_RANK3_SAVED_VALUE_FINGERPRINTS")
    return {key: state[key] for key in ("adapter", "optimizer", "scheduler")}


def inspect(archive, *, ro=False):
    scope = doc(RUN / "off-scope.json", SCOPE_SHA, ro=ro)
    owner = doc(RUN / "training-outcome.json", OUTCOME_SHA, ro=ro)
    doc(RUN / "worker-outcome.json", WORKER_SHA, ro=ro)
    stage = doc(RUN / "asset-stage-record.json", STAGE_SHA, ro=ro)
    need(scope["request"] == owner["request"] == stage["request"] == SCOPE and scope["label"] == RUN.name
         and scope["parent"] == PARENT and scope["node"] == ORIGINAL_NODE
         and owner["completed"] is False and owner["clean_post"] is True and owner["error"] is None
         and all(owner["phases"][phase]["row"][:7] == archive["actual_" + phase][:7] for phase in ("gpu", "post")),
         "EXACT_RETAINED_ORIGINAL_OWNER_FAILURE_AND_CLEAN_POST")
    manifest = doc(RUN / "framework-installed-files.json", {k: stage["framework"]["manifest"][k]
                   for k in ("bytes", "SHA256")}, 2 << 20, ro=ro)
    need(len(manifest) == stage["framework"]["files"] == 393 and FOUR <= set(manifest),
         "EXACT_393_FRAMEWORK_MANIFEST_AND_REQUIRED_NATIVE_READER")
    provider = {name: manifest[name] for name in sorted(FOUR)}
    for name, pin in provider.items():
        pinned(RUN / "framework" / name, 2 << 20, pin, ro=ro)
    ranks = []
    root = CP.parent / "minicpm-usgs-witness"
    for rank, witness in enumerate(archive["rank_terminal_fields"]):
        result = doc(root / f"rank-{rank:02d}/result.json", witness["result_SHA256"], 8 << 20, ro)
        ranks.append(rank_state(rank, result))
    need(all(value == ranks[0] for value in ranks), "EXACT_ALL_EIGHT_ARCHIVED_CPU_COMPARABLE_STATES")
    need(CP.resolve(strict=True) == CP and {p.name for p in CP.iterdir()} == CORE | ANCILLARY,
         "EXACT_17_NATIVE_CP3_MEMBERS")
    pins = {name: pinned(CP / name, 256 << 20, ro=ro)[0] for name in sorted(CORE | ANCILLARY)}
    producer = RUN / "resumed-checkpoint-3-files.json"
    producer_pin = None
    if producer.exists() or producer.is_symlink():
        producer_pin, raw = pinned(producer, 32768, keep=True, ro=ro)
        value = json.loads(raw)
        need(value["global_step"] == 3 and value["member_count"] == 14
             and value["files"] == {name: pins[name] for name in CORE}, "ORIGINAL_CP3_PRODUCER_INVENTORY_DIFFERS")
    return dict(original_scope=SCOPE, original_GPU=archive["actual_gpu"][0], original_post=archive["actual_post"][0],
                files=pins, rank_state=ranks[0], original_producer_inventory=producer_pin, framework_provider=provider)
