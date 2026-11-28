"""One HOST keeper for the independently staged, original Gemma CP20 diagnostic."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import stat
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
PREDECESSOR = "beee3228972146a0a68d2fc4f23fcaa1"
FAILED_V2 = "8e44410c8bd443aeb1a6062dd0607cb7"
FAILED_V2_STAGE_SHA = "e950a4d225ebf43bafa3e7e69252c0aeb375804595d4f133c882c5a8adf71678"
CACHE_CPU_REQUEST = "063abb819eab4803a4accd3821a2b726"
CACHE_RESULT = R / "results" / ("training-gemma-resume21-cold-cache-" + CACHE_CPU_REQUEST) / "result.json"
CACHE_RESULT_SHA = "269c727018cd533fe2b0a419ae756a7a427bae37c0d65fb718d5f1c259ea1685"
CACHE_CPU_MANIFEST = "2f523de3e6f927265741cbfe902376af288eb0d00b5ca023ae0041c9e983a51c"
CACHE_RESULT_BYTES = 5049
VIEW_SHA = "74fd9aad043441b7e29578223605a0030a93c5c9614057707b381175cda9a0cc"
WORKER_SHA = "b6f2fb0f55f937a10c13cf2d4465659d5c90d421a932e33cf2eaa6b10633703b"
WORKER_MEMBERS = {
    "owner.py": dict(bytes=38436, SHA256="5e3a36ab30f5c9c98ca4cf919f5270af7b4675195786e99163c66a1e77021eee"),
    "private_cache.py": dict(bytes=2019, SHA256="3a0b4472c91a3c247561ad893c794c2c19a1ba2a360d6a6ed82be41f0f5952c6"),
}
LAST_OBSERVED_HOLDER = "1103606.5353"
LAST_OBSERVED_LABEL = "training80-dcu-standby-ee25521c7f1a-f13r1n12"
BASE_SHA = "a0ae36f5c810ee4294fda03be4c0cc340a52b413ceb2534d455c4441f81d37db"
CORRECTION_ID = "c8c5d73277c44ad4bffe402e0afe39d6"
CORRECTION = R / "results" / ("gemma-cp20-actual-original-accounting-correction-" + CORRECTION_ID + ".json")
CORRECTION_SHA = "ff0bd49ad981ccb4147d25ca9378fd23662db2a434af502386723825c379e778"
CP20_PROOF_SHA = "8640239b01279a59261e1b370e5f8aebd833b11f31d60662c2a19643f7ad2040"
GATE_SHA = "ba9e7917eb04b298de2104aa5fce80f38b19aa39486d18a2f1f681f446c07a09"
PARENT, NODE, UID = "1103606", "f13r1n12", 154459
HOST = "/usr/local/python3.12/bin/python3"
WHOLE, INSIDE = 2400, 1980
NUMBERED = re.compile(PARENT + r"\.(\d+)")
LABEL_RE = re.compile(r"[a-zA-Z0-9_-]{1,120}")
HEX = re.compile("[0-9a-f]{64}")
COLUMNS = ["JobIDRaw", "JobName", "State", "ExitCode", "ElapsedRaw", "NodeList", "AllocTRES", "Start", "End"]
HISTORY = [
    ["1103606.851", "training-gemma-usgs72-continuous25-supervisor-v2-gpu", "COMPLETED", "0:0", "183", NODE,
     "cpu=64,gres/dcu=8,mem=224000M,node=1", "2026-11-22T00:46:09", "2026-11-22T00:49:12"],
    ["1103606.852", "training-gemma-usgs72-continuous25-supervisor-v2-post", "COMPLETED", "0:0", "0", NODE,
     "cpu=2,mem=4G,node=1", "2026-11-22T00:49:15", "2026-11-22T00:49:15"],
    ["1103606.853", "gemma-usgs72-original851-independent-terminal-v2", "COMPLETED", "0:0", "1", NODE,
     "cpu=2,mem=4G,node=1", "2026-11-22T00:49:25", "2026-11-22T00:49:26"],
]


PRIOR_DIAGNOSTIC = [
    ["1103606.5293", "gemma-usgs72-resume21-8e44410c8bd4-stage", "COMPLETED", "0:0", "5", NODE,
     "cpu=2,mem=8G,node=1", "2026-11-28T15:03:30", "2026-11-28T15:03:35"],
    ["1103606.5349", "gemma-usgs72-resume21-8e44410c8bd4-gpu", "FAILED", "2:0", "67", NODE,
     "cpu=64,gres/dcu=8,mem=224000M,node=1", "2026-11-28T15:44:43", "2026-11-28T15:45:50"],
    ["1103606.5350", "gemma-usgs72-resume21-8e44410c8bd4-post", "COMPLETED", "0:0", "0", NODE,
     "cpu=2,mem=8G,node=1", "2026-11-28T15:45:53", "2026-11-28T15:45:53"],
]
CACHE_CPU_ROW = ["1103606.5358", "gemma-resume21-cold-cache-063abb819eab", "COMPLETED", "0:0", "19", NODE,
                 "cpu=4,mem=8G,node=1", "2026-11-28T16:14:53", "2026-11-28T16:15:12"]


def need(ok, code):
    if not ok:
        raise ValueError(code)


def expected_correction():
    return dict(request=CORRECTION_ID, rc=0, original_checkpoint_scope="247fa3682a114542ac3640fbc726aaae",
                original_step_actual="1103606.851", mistaken_previous_accounting_id="1194900.851",
                actual_accounting=HISTORY, old_checkpoint_content_receipt_SHA256=CP20_PROOF_SHA,
                validated_same_current_inode_and_exact_bytes_unchanged=14, underlying_original_gate_SHA256=GATE_SHA,
                file_bytes_rehashed_in_this_request=0, prior_bytes_independently_cached=358258232, no_Slurm_launch=True)


def verify_correction(value, rows):
    need(value == expected_correction() and value["no_Slurm_launch"] is True
         and all(type(value[key]) is int for key in ("rc", "validated_same_current_inode_and_exact_bytes_unchanged",
                                                     "file_bytes_rehashed_in_this_request", "prior_bytes_independently_cached")),
         "EXACT_ORIGINAL_CP20_ACCOUNTING_CORRECTION")
    for row in [*HISTORY, STAGE_ROW]:
        need([item for item in rows if item[0] == row[0]] == [row], "EXACT_LIVE_HISTORIC_AND_STAGE_ROWS")


def source_module(name, path, raw):
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def configure(path, pin):
    global REQUEST, LABEL, ROOT, WORKER, STAGE_SHA, STAGE_ROW, PREFLIGHT_SHA, SCOPE_SHA, PORT
    need(path.is_absolute() and path.resolve(strict=True) == path and HEX.fullmatch(pin),
         "CANONICAL_BOUND_SUCCESSOR_SCOPE_FILE")
    status = path.lstat()
    need(stat.S_ISREG(status.st_mode) and 0 < status.st_size <= 8192
         and (os.name == "nt" or status.st_uid == UID and stat.S_IMODE(status.st_mode) == 0o600),
         "PRIVATE_BOUND_SUCCESSOR_SCOPE_FILE")
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)), "rb") as stream:
        body = stream.read(8193)
        final = os.fstat(stream.fileno())
    need(status.st_size == final.st_size == len(body) and status.st_ino == final.st_ino
         and status.st_dev == final.st_dev and status.st_mtime_ns == final.st_mtime_ns
         and sha256(body).hexdigest() == pin, "EXACT_AUTHENTICATED_SCOPE_BYTES")
    value = json.loads(body)
    need(set(value) == {"request", "port", "stage_SHA256", "stage_row", "preflight_SHA256"},
         "EXACT_SUCCESSOR_SCOPE_FIELDS")
    request, row = value["request"], value["stage_row"]
    need(re.fullmatch("[0-9a-f]{32}", request) and not request.startswith(
         (PREDECESSOR[:12], FAILED_V2[:12], CACHE_CPU_REQUEST[:12], "247fa3682a11", "66e39b4b1aeb"))
         and type(value["port"]) is int and 20000 <= value["port"] <= 60999 and value["port"] != 29932
         and type(row) is list and len(row) == 9
         and all(type(field) is str for field in row) and NUMBERED.fullmatch(row[0])
         and int(NUMBERED.fullmatch(row[0])[1]) > int(NUMBERED.fullmatch(CACHE_CPU_ROW[0])[1])
         and utc(row[7]) >= utc(CACHE_CPU_ROW[8])
         and row[1:4] == ["gemma-usgs72-resume21-" + request[:12] + "-stage", "COMPLETED", "0:0"]
         and row[5] == NODE and role_resources(row, False) and utc(row[7]) <= utc(row[8])
         and HEX.fullmatch(value["stage_SHA256"]) and HEX.fullmatch(value["preflight_SHA256"]),
         "EXACT_FRESH_V3_NAMESPACE_PORT_AND_ZERO_GRES_STAGE")
    REQUEST, LABEL = request, "gemma-usgs72-resume21-" + request[:12]
    ROOT = R / "results" / ("training-gemma-usgs72-resume21-light-" + request)
    WORKER = R / "incoming" / ("training-gemma-usgs72-resume21-owner-stage-" + request) / "owner"
    STAGE_SHA, STAGE_ROW, PREFLIGHT_SHA, SCOPE_SHA = value["stage_SHA256"], row, value["preflight_SHA256"], pin
    PORT = value["port"]


def load_sources(base_dir, keeper_pin, worker_dir=None):
    worker_dir = WORKER if worker_dir is None else worker_dir
    path = worker_dir / "owner.py"
    wanted = WORKER_MEMBERS[path.name]
    before = path.lstat()
    need(path.resolve(strict=True) == path and stat.S_ISREG(before.st_mode) and before.st_size == wanted["bytes"],
         "CANONICAL_FROZEN_WORKER")
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == wanted["SHA256"], "EXACT_OWNER_PY_SHA")
    owner = source_module("gemma_resume21_original_worker", path, raw)
    exact_manifest = owner.document(worker_dir / "SOURCE_FILES.json", WORKER_SHA, 8 << 10)
    need(exact_manifest == WORKER_MEMBERS, "EXACT_GENERATED_CC_WORKER_TWO_MEMBER_MANIFEST")
    owner.verify_source(WORKER_SHA)
    inventory = owner.document(HERE / "SOURCE_FILES.json", keeper_pin, 16 << 10)
    need(set(inventory) == {"keeper.py", "test_local.py", "HANDOFF.md", "prepare.py"}, "EXACT_KEEPER_SOURCE_SET")
    for name, expected in inventory.items():
        owner.match_file(HERE / name, expected, keep=False)
    base = owner.document(base_dir / "SOURCE_FILES.json", BASE_SHA, 64 << 10)["files"]
    dependencies = ("contract", "held_child", "slurm_accounting", "owned_processes", "rss_monitor",
                    "snapshot", "controller")
    modules = {}
    for name in dependencies:
        need(name not in sys.modules, "NO_PREEXISTING_LEGACY_PROVIDER")
        source = base_dir / (name + ".py")
        body, _ = owner.match_file(source, base[source.name])
        module = source_module(name, source, body)
        modules[name] = sys.modules[name] = module
    return owner, SimpleNamespace(**modules)


def run_query(argv, clock):
    value = subprocess.check_output(argv, env=dict(os.environ, TZ="UTC", LC_ALL="C"), timeout=min(10, clock.left(WHOLE, 12)))
    need(len(value) <= 4 << 20, "BOUNDED_LIVE_SCHEDULER_VIEW")
    return value.decode("utf-8", errors="strict").strip()


def accounting(clock, handles, query=run_query, *, since=None):
    argv = ["sacct", "-n", "-P", "-j", ",".join(handles), "-o",
            ",".join(COLUMNS).replace("JobName", "JobName%120")]
    if since is not None:
        argv.extend(["-S", since])
    lines = query(argv, clock).splitlines()
    rows = [line.split("|") for line in lines if line.strip()]
    need(len(rows) <= 18000 and all(len(row) == 9 for row in rows), "EXACT_NINE_COLUMN_UTC_ACCOUNTING")
    return rows


def utc(value):
    need(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", value), "FINITE_UTC_ACCOUNTING_TIME")
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp()


def field_map(data, sep):
    pairs = [atom.split("=", 1) for atom in data.split(sep) if "=" in atom]
    result = dict(pairs)
    need(len(result) == len(pairs), "UNIQUE_SCHEDULER_FIELDS")
    return result


def tres(data):
    value = field_map(data, ",")
    need(len(value) == len(data.split(",")), "ALL_TRES_FIELDS")
    return value


def role_resources(row, gpu):
    values = tres(row[6])
    if gpu:
        return values in [dict(cpu="64", node="1", mem=mem, **{"gres/dcu": "8"})
                          for mem in ("224000M", "218.75G")]
    return values in [dict(cpu="2", node="1", mem=mem) for mem in ("8192M", "8G")]


def row_closed(row, terminal, now):
    start, end = utc(row[7]), utc(row[8])
    need(NUMBERED.fullmatch(row[0]) and terminal(row) and row[4].isdigit() and 0 < start <= end <= now + 1
         and abs(end - start - int(row[4])) <= 1, "KNOWN_TERMINAL_FINITE_UTC_INTERVAL")
    return end


def hosts(value, clock, query):
    if re.fullmatch(r"f\d+r\d+n\d+", value):
        return {value}
    need(value not in ("", "(null)", "Unknown", "None assigned", "N/A"), "EXACT_HOST_MEMBERSHIP")
    names = query(["scontrol", "show", "hostnames", value], clock).splitlines()
    need(names and all(re.fullmatch(r"f\d+r\d+n\d+", name) for name in names), "EXACT_HOSTLIST_EXPANSION")
    return set(names)


def private_grant(path, pin, owner, keeper_pin, now):
    info = owner.canonical(path, stat.S_ISREG)
    need(info.st_uid == UID and stat.S_IMODE(info.st_mode) == 0o600, "PRIVATE_AUTHENTICATED_ROOT_GRANT")
    grant = owner.document(path, pin, 64 << 10)
    need(grant["request"] == REQUEST and grant["node"] == NODE and grant["parent"] == PARENT
         and grant["label"] == LABEL and grant["keeper_manifest_SHA256"] == keeper_pin
         and grant["worker_manifest_SHA256"] == WORKER_SHA
         and grant["stage_SHA256"] == STAGE_SHA and grant["correction_SHA256"] == CORRECTION_SHA
         and grant["scope_SHA256"] == SCOPE_SHA and grant["preflight_SHA256"] == PREFLIGHT_SHA
         and grant["cold_cache_5358_SHA256"] == CACHE_RESULT_SHA and grant["port"] == PORT
         and grant["root_GO"] is True and grant["ordinary_excluded"] is True
         and grant["single_gpu_attempt"] is True and grant["no_incumbent_signal"] is True
         and re.fullmatch("[0-9a-f]{32}", grant["dispatch_request"])
         and grant["dispatch_request"] != REQUEST
         and type(grant["issued_epoch"]) in (int, float) and math.isfinite(grant["issued_epoch"])
         and 0 <= now - grant["issued_epoch"] <= 65 and grant["valid_until"] >= now + WHOLE,
         "CURRENT_ROOT_ONLY_EXACT_ONE_ATTEMPT")
    return grant


def verify_holder_witness(release, grant, now):
    terminal, observed = release["holder_row"], release["holder_observed_running_row"]
    need(len(observed) == 9 and all(type(value) is str for value in observed)
         and NUMBERED.fullmatch(terminal[0])
         and int(NUMBERED.fullmatch(terminal[0])[1]) >= int(NUMBERED.fullmatch(LAST_OBSERVED_HOLDER)[1])
         and terminal[0] == observed[0] == grant["bound_holder_step"]
         and (terminal[0] != LAST_OBSERVED_HOLDER or (terminal[1] == LAST_OBSERVED_LABEL
              and terminal[6] == "cpu=8,gres/dcu=8,mem=16G,node=1"))
         and observed[1] == terminal[1] and observed[2:4] == ["RUNNING", "0:0"]
         and observed[5:8] == terminal[5:8] and observed[8] == "Unknown"
         and observed[4].isdigit() and int(observed[4]) <= int(terminal[4])
         and utc(observed[7]) <= release["holder_observed_epoch"] <= utc(terminal[8]) + 1
         and 0 <= now - release["holder_observed_epoch"] <= 300
         and grant["holder_owner_SHA256"] == release["holder_owner_SHA256"]
         and HEX.fullmatch(grant["holder_owner_SHA256"])
         and grant["holder_worker_SHA256"] == release["holder_worker_SHA256"]
         and HEX.fullmatch(grant["holder_worker_SHA256"])
         and grant["holder_live_witness_SHA256"] == release["holder_live_witness_SHA256"]
         and HEX.fullmatch(grant["holder_live_witness_SHA256"]),
         "EXACT_RECENT_5353_OR_LATER_AUTHENTICATED_LIVE_WORKER_RECEIPTS")


def verify_release(release, owner, port, terminal, now):
    holder, post, physical = (release[key] for key in ("holder_row", "post_row", "post_physical"))
    need(all(type(item) is list and len(item) == 9 and all(type(field) is str for field in item)
             for item in (holder, post)), "HOLDER_AND_INDEPENDENT_POST_ROW_EXTENT")
    h = tres(holder[6])
    p = tres(post[6])
    end = row_closed(holder, terminal, now)
    row_closed(post, terminal, now)
    need(holder[5] == post[5] == NODE and holder[2:4] == post[2:4] == ["COMPLETED", "0:0"]
         and LABEL_RE.fullmatch(holder[1]) and LABEL_RE.fullmatch(post[1])
         and h.get("gres/dcu") == "8" and set(h) == {"cpu", "gres/dcu", "mem", "node"} and h["node"] == "1"
         and set(p) == {"cpu", "mem", "node"} and p["node"] == "1" and end <= utc(post[7])
         and holder[0] != post[0] and HEX.fullmatch(release["holder_owner_SHA256"])
         and release["authenticated_original_holder"] is release["independent_observer"] is True,
         "EXACT_PREVIOUS_EIGHT_CARD_HOLDER_AND_INDEPENDENT_ZERO_GRES_POST")
    proof_request = release["observation_request"]
    need(re.fullmatch("[0-9a-f]{32}", proof_request), "EXACT_INDEPENDENT_RELEASE_OBSERVATION_REQUEST")
    run = dict(request=proof_request, boot_id=physical["boot_id"], port=port, pci=physical["pci"])
    need(owner.physical(physical, run, "post") == post[0], "EXACT_PREVIOUS_HOLDER_CLEANUP")
    return holder, post, dict(run, request=REQUEST)


def setup_controller(base, query):
    c = base.controller
    base.contract.ROOT = ROOT
    c.ROOT, c.LABEL, c.REQUEST, c.COLUMNS = ROOT, LABEL, REQUEST, COLUMNS
    c.query = query
    c.rows = lambda clock: accounting(clock, [PARENT], query, since="2026-11-22T00:00:00")

    def exact_argv(phase, command, seconds):
        argv = base.contract.step_argv(phase, command, seconds)
        argv[argv.index("--job-name=" + base.contract.LABEL + "-" + phase)] = "--job-name=" + LABEL + "-" + phase
        if phase != "gpu":
            argv[argv.index("--mem=4096M")] = "--mem=8192M"
        return argv

    c.step_argv = exact_argv
    return c


def check_site(clock, controller, base, holder, post, allowed, query):
    job = query(["scontrol", "show", "job", PARENT, "-o"], clock).splitlines()
    need(len(job) == 1, "EXACT_PARENT_CONTROLLER_ROW")
    data = field_map(job[0], " ")
    need(data["JobId"] == PARENT and data["JobState"] == "RUNNING" and data["UserId"].endswith(f"({UID})")
         and NODE in hosts(data["NodeList"], clock, query) and utc(data["EndTime"]) >= time.time() + clock.left(WHOLE),
         "EXACT_ALLOCATION_UID_NODE_WINDOW")
    queue = query(["squeue", "--steps", "-h", "-j", PARENT, "-o", "%i|%N"], clock)
    for step, placement in base.contract.parse_step_membership(queue):
        need(NODE not in hosts(placement, clock, query), "LIVE_SQUEUE_NODE_OCCUPIED")
    control = query(["scontrol", "show", "step", PARENT, "--oneliner"], clock).splitlines()
    for line in control:
        fields = field_map(line, " ")
        step = fields["StepId"]
        need(step.startswith(PARENT + "."), "EXACT_STEP_CONTROLLER_PARENT")
        if step in (PARENT + ".batch", PARENT + ".extern"):
            continue
        need(NUMBERED.fullmatch(step) and "NodeList" in fields and "State" in fields,
             "EXACT_NUMBERED_CONTROL_STEP_FIELDS")
        if NODE in hosts(fields["NodeList"], clock, query):
            need(fields["State"] in base.slurm_accounting.TERMINAL, "LIVE_SCONTROL_NODE_OCCUPIED")

    rows = controller.rows(clock)
    need(len([row for row in rows if row[0] == PARENT and row[2] == "RUNNING"]) == 1,
         "EXACT_ALLOCATED_ACCOUNTING_PARENT")
    for row in (holder, post):
        need([actual for actual in rows if actual[0] == row[0]] == [row], "EXACT_BOUND_HOLDER_RELEASE_LIVE_ROWS")
    floor = int(NUMBERED.fullmatch(holder[0])[1])
    seen = set()
    for row in rows:
        handle = NUMBERED.fullmatch(row[0])
        if not handle or int(handle[1]) <= floor:
            continue
        need(row[0] not in seen, "NO_DUPLICATE_NEW_NUMBERED_ACCOUNTING")
        seen.add(row[0])
        if row[5] in ("", "Unknown", "(null)", "N/A", "None assigned"):
            raise ValueError("LATER_UNCLASSIFIABLE_ACCOUNTING_PLACEMENT")
        if NODE not in hosts(row[5], clock, query):
            continue
        need(base.contract.allocated(row[6]) == 0, "LATER_EIGHT_CARD_HOLDER_REQUIRES_OWN_RELEASE")
        row_closed(row, base.slurm_accounting.is_terminal, time.time())
    for phase in ("pre", "gpu", "post"):
        name = LABEL + "-" + phase
        need([row for row in rows if row[1] == name] == ([allowed] if phase == "pre" and allowed else []),
             "EXCLUSIVE_NEW_PHASE_ACCOUNTING_NO_REPLAY")


@contextmanager
def shared_lock(clock):
    import fcntl

    path = R / "results" / ".training80-dcu-standby.lock"
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        before, info = path.lstat(), os.fstat(fd)
        need(stat.S_ISREG(info.st_mode) and info.st_uid == UID
             and (before.st_dev, before.st_ino) == (info.st_dev, info.st_ino), "EXACT_SHARED_STANDBY_LOCK_INODE")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        clock.left(WHOLE, 2300)
        yield fd
    finally:
        os.close(fd)


def command(args, role, **extra):
    values = dict(base=str(args.base), manifest_sha=args.manifest_sha, scope_file=str(args.scope_file),
                  scope_sha=args.scope_sha, **extra)
    argv = [HOST, "-I", "-S", "-B", str(HERE / "keeper.py"), role]
    for key, value in values.items():
        argv += ["--" + key.replace("_", "-"), str(value)]
    return argv


def valid_phase(result, phase, terminal, *, success=True):
    row = result["terminal"]["row"]
    need(result["srun_invoked"] is True and result["terminal"]["terminal_visible"] is True
         and terminal(row) and row[1] == LABEL + "-" + phase and row[5] == NODE
         and role_resources(row, phase == "gpu") and result["held"].get("reaped") is True,
         "EXACT_HELD_NUMBERED_TERMINAL_AND_RESOURCES")
    row_closed(row, terminal, time.time())
    if success:
        need(result["passed"] is True and row[2:4] == ["COMPLETED", "0:0"], "EXACT_SUCCESSFUL_ROLE")
    return row


def validate_cache_proof(proof):
    need(proof["request"] == CACHE_CPU_REQUEST and proof["step"] == CACHE_CPU_ROW[0]
         and proof["source_manifest_SHA256"] == CACHE_CPU_MANIFEST and proof["previous_step"] == "1103606.5349"
         and proof["input_extent_SHA256"] == dict(bytes=602794, SHA256=VIEW_SHA)
         and proof["passed"] is proof["pass_native"] is proof["private_scratch_removed"] is True
         and proof["prior_replay"] is proof["training_ready"] is False
         and proof["planned_rows"] == proof["actual_native_rows"] == 800
         and proof["GPU"] == proof["model_loads"] == proof["actual_optimizer_updates"] == proof["alternate_routes"]
         == proof["cache_rewrites"] == 0, "EXACT_REAL_5358_NATIVE_800_WITHOUT_CACHE_REROUTE")


def original_and_stage(owner, clock, query):
    fixed = [*HISTORY, *PRIOR_DIAGNOSTIC, CACHE_CPU_ROW, STAGE_ROW]
    historical = accounting(clock, [row[0] for row in fixed], query, since="2026-11-22T00:00:00")
    for expected in [*PRIOR_DIAGNOSTIC, CACHE_CPU_ROW]:
        need([row for row in historical if row[0] == expected[0]] == [expected], "EXACT_5358_AND_ORIGINAL_FAILED_SCOPE_ACCOUNTING")
    raw, stamp = owner.nofollow(CACHE_RESULT, CACHE_RESULT_BYTES, CACHE_RESULT_SHA)
    need(stamp["bytes"] == CACHE_RESULT_BYTES, "EXACT_5358_RESULT_EXTENT")
    validate_cache_proof(json.loads(raw))
    predecessor = R / "results" / ("training-gemma-usgs72-resume21-light-" + FAILED_V2)
    previous_stage = owner.document(predecessor / "stage/complete.json", FAILED_V2_STAGE_SHA, 16 << 10)
    need(previous_stage["request"] == FAILED_V2 and previous_stage["stage_step"] == "1103606.5293"
         and previous_stage["port"] != PORT, "EXACT_PRESERVED_5349_SCOPE_AND_NEW_PORT")
    verify_correction(owner.document(CORRECTION, CORRECTION_SHA, 32 << 10), historical)
    gate = owner.document(owner.ORIGINAL / "continuous-independent-terminal.json", GATE_SHA, 16 << 10)
    frozen = owner.checkpoint_gate(gate)
    _, staged, docs = owner.load_stage(REQUEST, STAGE_SHA)
    config = docs["native-config.json"]
    need(staged["stage_step"] == STAGE_ROW[0] and staged["source_manifest_SHA256"] == WORKER_SHA
         and staged["original_step"] == "1103606.851" and staged["original_cp20_proof_SHA256"] == CP20_PROOF_SHA
         and staged["superseded_original_step"] == "1194900.851"
         and staged["original_CP20_correction_SHA256"] == CORRECTION_SHA and staged["port"] == PORT
         and docs["assets.json"]["view"]["bytes"] == 602794 and docs["assets.json"]["view"]["SHA256"] == VIEW_SHA
         and config["checkpoint"] == str(owner.CHECKPOINT) and config["checkpoint_step"] == 20
         and config["checkpoint_files"] == {name: dict(bytes=row["bytes"], SHA256=row["SHA256"])
                                             for name, row in frozen.items()},
         "PROVEN_STAGE_CP20_GATE_AND_EXPLICIT_SUPERSESSION")
    return staged


def static_proof(owner):
    raw, stamp = owner.nofollow(ROOT / "stage/login-mount-preflight.json", 64 << 10, PREFLIGHT_SHA)
    proof = json.loads(raw)
    matrix = proof["mount_matrix"]
    expected = dict(source="/usr/local/hyhal", target="/opt/hyhal", mode="ro", validation="host_type_canonical")
    need(proof["request"] == REQUEST and proof["stage_SHA256"] == STAGE_SHA
         and proof["source_manifest_SHA256"] == WORKER_SHA and proof["original_accounting_correction_SHA256"] == CORRECTION_SHA
         and proof["passed"] is proof["no_scheduler_calls"] is True
         and proof["GPU_GO"] is proof["effective_guest_mounts_verified"] is False
         and len(matrix) == 15 and matrix.count(expected) == 1
         and proof["hyhal_alias"]["canonical_source"] == "/usr/local/hyhal"
         and proof["hyhal_alias"]["approved_alias"] == "/opt/hyhal" and proof["hyhal_alias"]["symlink"] is True
         and proof["non_runnable_preview"]["request"] == REQUEST, "AUTHENTICATED_BEFORE_RELEASE_STATIC_MOUNT_RECEIPT")
    return dict(proof, installed_epoch=stamp["file_identity"][-1] / 1e9)


def finalized_preview(proof, active_pin, physical_pin):
    import shlex

    result = dict(proof["non_runnable_preview"])
    argv = list(result["exec_argv"])
    shell = argv[-1]
    for placeholder, pin in (("<FUTURE_AUTHORITY_SHA256>", active_pin), ("<FUTURE_PRE_SHA256>", physical_pin)):
        encoded = shlex.quote(placeholder)
        need(HEX.fullmatch(pin) and shell.count(encoded) == 1, "EXACT_PREVIEW_FUTURE_DIGEST_TOKEN")
        shell = shell.replace(encoded, pin, 1)
    result["exec_argv"] = argv[:-1] + [shell]
    return result


def run_once(args, owner, base, query=run_query):
    now = time.time()
    grant = private_grant(args.grant, args.grant_sha, owner, args.manifest_sha, now)
    clock = base.contract.Clock(now)
    controller = setup_controller(base, query)
    term = base.slurm_accounting.is_terminal
    result, error, post_ok, native, gpu_row, pre_row, after = {}, None, False, None, None, None, None
    role = "source_history"
    static_preflight = static_proof(owner)
    with shared_lock(clock):
        stage = original_and_stage(owner, clock, query)
        release = owner.document(args.release, grant["holder_release_SHA256"], 64 << 10)
        holder, released, shape = verify_release(release, owner, stage["port"], term, time.time())
        verify_holder_witness(release, grant, time.time())
        need(static_preflight["installed_epoch"] <= utc(holder[8]) + 1, "STATIC_HOST_PROOF_BEFORE_HOLDER_RELEASE")
        check_site(clock, controller, base, holder, released, None, query)
        private_grant(args.grant, args.grant_sha, owner, args.manifest_sha, time.time())
        need(not (ROOT / "resumed").exists(), "ORIGINAL_DIAGNOSTIC_OUTPUT_MUST_BE_ABSENT")
        authority = ROOT / "authority"
        authority.mkdir(mode=0o700)
        dispatch_sha = owner.put(authority / "dispatch.json", dict(request=REQUEST, dispatch_request=grant["dispatch_request"],
            source_manifest_SHA256=args.manifest_sha, grant_SHA256=args.grant_sha, correction_SHA256=CORRECTION_SHA,
            holder_release_SHA256=grant["holder_release_SHA256"], stage_SHA256=STAGE_SHA,
            preflight_SHA256=PREFLIGHT_SHA, scope_SHA256=SCOPE_SHA, cold_cache_5358_SHA256=CACHE_RESULT_SHA,
            holder_live_witness_SHA256=grant["holder_live_witness_SHA256"], epoch=clock.epoch))
        try:
            role = "pre"
            result[role] = controller.execute_step(role, command(args, "pre"), clock)
            pre_row = valid_phase(result[role], role, term)
            pre_path = authority / "pre.json"
            pre_raw, pre_pin = owner.nofollow(pre_path, 32 << 10)
            before = json.loads(pre_raw)
            need(owner.physical(before, shape, "pre") == pre_row[0], "EXACT_NEW_PRE_TERMINAL_STEP")
            role = "final_admission"
            check_site(clock, controller, base, holder, released, pre_row, query)
            private_grant(args.grant, args.grant_sha, owner, args.manifest_sha, time.time())
            run = dict(**shape, label=LABEL, parent=PARENT, node=NODE, stage_SHA256=STAGE_SHA,
                       source_manifest_SHA256=WORKER_SHA, pre_SHA256=pre_pin["SHA256"],
                       root_GO=True, ordinary_excluded=True, holder_release_SHA256=grant["holder_release_SHA256"],
                       original_accounting_correction_SHA256=CORRECTION_SHA, original_gate_SHA256=GATE_SHA,
                       keeper_manifest_SHA256=args.manifest_sha, dispatch_SHA256=dispatch_sha,
                       preflight_SHA256=PREFLIGHT_SHA, scope_SHA256=SCOPE_SHA, cold_cache_5358_SHA256=CACHE_RESULT_SHA,
                       epoch=clock.epoch, deadline=clock.epoch + WHOLE, native_deadline=clock.epoch + INSIDE)
            run_path = authority / "run.json"
            run_pin = owner.put(run_path, run)
            geometry = owner.gpu_argv(SimpleNamespace(request=REQUEST, authority=run_path, authority_sha=run_pin,
                                                        pre=pre_path, pre_sha=pre_pin["SHA256"]))
            need(geometry["gpus"] == 8 and geometry["n_tasks"] == 1 and geometry["cpus"] == 64
                 and geometry["memory_MiB"] == 224000 and geometry["label"] == LABEL + "-gpu",
                 "EXACT_RENDERED_NATIVE_STEP")
            need(geometry == finalized_preview(static_preflight, run_pin, pre_pin["SHA256"]),
                 "ACTUAL_GPU_ARGV_MATCHES_BEFORE_HOLDER_RELEASE_PREVIEW")
            plan_sha = owner.put(authority / "guest-argv.json", geometry)
            role = "gpu"
            owner.put(authority / "gpu-once.json", dict(request=REQUEST, dispatch_SHA256=dispatch_sha,
                native_authority_SHA256=run_pin, native_argv_SHA256=plan_sha, bounded_max_updates=1))
            result[role] = controller.execute_step(role, command(args, "gpu", run_sha=run_pin, argv_sha=plan_sha), clock)
        except BaseException as exc:
            error = safe_error(role, exc)
        finally:
            if "gpu" in result or (authority / "gpu-once.json").exists():
                try:
                    observed = controller.one_row(LABEL + "-gpu", clock)
                    if term(observed) and observed[5] == NODE and role_resources(observed, True):
                        gpu_row = observed
                        row_closed(gpu_row, term, time.time())
                        seen_pin = owner.put(authority / "gpu-terminal.json", gpu_row)
                        result["post"] = controller.execute_step("post", command(args, "post", gpu_row_sha=seen_pin), clock)
                        post_row = valid_phase(result["post"], "post", term)
                        after = owner.document(authority / "post.json")
                        need(owner.physical(after, shape, "post") == post_row[0]
                             and after["monotonic_ns"] > before["monotonic_ns"]
                             and utc(gpu_row[8]) <= utc(post_row[7]),
                             "EXACT_INDEPENDENT_POST_CHRONOLOGY_AND_CLEANUP")
                        post_ok = True
                except BaseException as exc:
                    error = dict(prior=error, post=safe_error("post", exc))
            if (ROOT / "native-outcome.json").is_file():
                native = owner.document(ROOT / "native-outcome.json", limit=2 << 20)
            out = dict(request=REQUEST, dispatch_SHA256=dispatch_sha, correction_SHA256=CORRECTION_SHA,
                       stage_SHA256=STAGE_SHA, original_gate_SHA256=GATE_SHA, planned_updates=1, planned_forwards=32,
                       phases=result, failure=error, native_outcome_present=bool(native), independent_post_clean=post_ok,
                       gpu_terminal=gpu_row, release_permitted=bool(post_ok and native and native["cleanup_complete"]
                                                                    and result.get("gpu", {}).get("held", {}).get("reaped") is True),
                       independent_terminal_reader_required=True)
            owner.put(ROOT / "keeper-outcome.json", out)
    return out


def safe_error(phase, exc):
    return dict(phase=phase, type=type(exc).__name__,
                reason_code=str(exc) if re.fullmatch("[A-Z0-9_]+", str(exc)) else None,
                message_SHA256=sha256(str(exc).encode()).hexdigest())


def on_step(gpu):
    step = PARENT + "." + os.environ.get("SLURM_STEP_ID", "")
    need(os.geteuid() == UID and socket.gethostname().split(".")[0] == NODE
         and os.environ.get("SLURM_JOB_ID") == PARENT and NUMBERED.fullmatch(step),
         "ACTUAL_COMPUTE_UID_NODE_NUMBERED_STEP")
    need(any(f"/job_{PARENT}/step_{step.rsplit('.', 1)[1]}/" in line + "/"
             for line in Path("/proc/self/cgroup").read_text().splitlines()), "EXACT_COMPUTE_CGROUP")
    if not gpu:
        need(os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)"), "EXACT_ZERO_GRES_HOST_COMPUTE")
    return step


def pid_group(pid, step):
    needle = f"/job_{PARENT}/step_{step.rsplit('.', 1)[1]}/"
    lines = Path(f"/proc/{pid}/cgroup").read_text().splitlines()
    return any(needle in line + "/" for line in lines)


def step_leftovers(step):
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            if entry.stat().st_uid == UID and pid_group(entry.name, step):
                fields = (entry / "stat").read_text().rsplit(") ", 1)[1].split()
                if fields[0] not in ("Z", "X"):
                    found.append(int(entry.name))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return found


def physical_role(args, owner, base):
    pre = args.mode == "pre"
    step = on_step(False)
    _, staged, _ = owner.load_stage(REQUEST, STAGE_SHA)
    base.snapshot.NODE = NODE
    value = base.snapshot.snapshot(False)
    with socket.socket() as s:
        s.bind(("127.0.0.1", staged["port"]))
    value.update(request_id=REQUEST, phase=args.mode, master_port=staged["port"], master_port_available=True)
    need(value["step"] == step, "EXACT_PHYSICAL_NUMBERED_STEP")
    if not pre:
        gpu = owner.document(ROOT / "authority/gpu-terminal.json", args.gpu_row_sha, 16 << 10)
        native = owner.document(ROOT / "native-outcome.json", limit=2 << 20)
        need(gpu[5] == NODE and role_resources(gpu, True) and base.slurm_accounting.is_terminal(gpu)
             and native["step"] == gpu[0] and native["request"] == REQUEST and native["boot_id"] == value["boot_id"],
             "POST_BINDS_EXACT_TERMINAL_AND_ACTUAL_COMPUTE_OWNER")
        current = base.owned_processes.snapshot()
        remaining = step_leftovers(gpu[0])
        for item in native["owners"].values():
            observed = current.get(item["PID"])
            if observed and observed["startticks"] == item["startticks"] and observed["state"] not in ("Z", "X"):
                remaining.append(item["PID"])
        value.update(owned_processes_remaining=sorted(set(remaining)), owned_registry_present=True,
                     held_reaped=native["held_cleanup"].get("reaped"),
                     normal_native_exit=native["native_returncode"] == 0)
    pin = owner.put(ROOT / "authority" / (args.mode + ".json"), value)
    need(value["kfd_holder_count"] == 0 and value["full_fd_inventory_performed"] is True,
         "FULL_HOST_KFD_AND_SAME_UID_FD_CLEAR")
    if not pre:
        need(value["owned_processes_remaining"] == [] and value["held_reaped"] is True,
             "EXACT_OWNED_COMPUTE_TREE_REAPED")
    return dict(step=step, SHA256=pin, phase=args.mode)


BOOTSTRAP = ("import os,sys;"
             "assert sys.stdin.buffer.readline(4)==b'GO\\n';"
             "os.execv(sys.argv[1],sys.argv[1:])")


def compute_gpu(args, owner, base):
    step = on_step(True)
    authority = ROOT / "authority"
    run = owner.document(authority / "run.json", args.run_sha, 16 << 10)
    before = owner.document(authority / "pre.json", run["pre_SHA256"], 32 << 10)
    command_file = owner.document(authority / "guest-argv.json", args.argv_sha, 64 << 10)
    once = owner.document(authority / "gpu-once.json", limit=16 << 10)
    clock = base.contract.Clock(run["epoch"])
    live_boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    need(run["request"] == once["request"] == REQUEST and run["boot_id"] == live_boot
         and run["original_accounting_correction_SHA256"] == CORRECTION_SHA and run["original_gate_SHA256"] == GATE_SHA
         and run["keeper_manifest_SHA256"] == args.manifest_sha and run["stage_SHA256"] == STAGE_SHA
         and run["preflight_SHA256"] == PREFLIGHT_SHA and run["scope_SHA256"] == SCOPE_SHA
         and run["cold_cache_5358_SHA256"] == CACHE_RESULT_SHA
         and once["native_authority_SHA256"] == args.run_sha and once["native_argv_SHA256"] == args.argv_sha
         and once["dispatch_SHA256"] == run["dispatch_SHA256"], "ACTUAL_GPU_BOUND_EXACT_HOST_ONCE")
    owner.physical(before, run, "pre", now_ns=time.monotonic_ns())
    geometry = owner.gpu_argv(SimpleNamespace(request=REQUEST, authority=authority / "run.json", authority_sha=args.run_sha,
                                             pre=authority / "pre.json", pre_sha=run["pre_SHA256"]))
    need(geometry == command_file, "EXACT_FROZEN_NATIVE_ARGV_IN_ACTUAL_GPU_STEP")
    registry, cleanup_errors = {}, []
    child, anchor, rc, failure, held, tree = None, {}, None, None, {}, {}
    metrics = dict(samples=0, sampled_group_peak_RSS_bytes=0, soft_limit_bytes=base.rss_monitor.RSS_SOFT_BYTES,
                   soft_limit_exceeded=False, hard_limit=False)
    owned = base.owned_processes
    original_detector = owned.native_command

    def exact_native_command(argv, _):
        try:
            i = argv.index(b"--output_dir")
            return argv[i + 1] == str(ROOT / "resumed/train").encode() and b"gemma_domain_resume_witness" in argv
        except (ValueError, IndexError):
            return False

    owned.native_command = exact_native_command
    ident = owned.snapshot()[os.getpid()]
    owner.put(ROOT / "compute-owner.json", dict(step=step, request=REQUEST, boot_id=live_boot, PID=os.getpid(),
                                              startticks=ident["startticks"], cgroup_match=True))
    previous = signal.getsignal(signal.SIGTERM)

    def stop(*_):
        raise TimeoutError("OWNED_COMPUTE_STOP")

    signal.signal(signal.SIGTERM, stop)
    try:
        with (ROOT / "native.stdout").open("xb") as out, (ROOT / "native.stderr").open("xb") as err:
            child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", BOOTSTRAP, *geometry["exec_argv"]],
                                     stdin=subprocess.PIPE, stdout=out, stderr=err, start_new_session=True)
            anchor = dict(PID=child.pid, PGID=child.pid, start_new_session=True)
            row = owned.snapshot()[child.pid]
            need(row["PPID"] == os.getpid() and row["PGID"] == child.pid and pid_group(child.pid, step),
                 "EXACT_HELD_COMPUTE_CHILD_PID_STARTTICKS")
            registry[child.pid] = {key: row[key] for key in ("PID", "PPID", "PGID", "startticks", "state")}
            owner.put(ROOT / "compute-held-child.json", registry[child.pid])
            owner.physical(before, run, "pre", now_ns=time.monotonic_ns())
            child.stdin.write(b"GO\n")
            child.stdin.flush()
            child.stdin.close()
            while child.poll() is None:
                clock.left(INSIDE)
                owned.refresh(registry, ROOT / "resumed")
                need(base.rss_monitor.sample_group_rss(registry, metrics), "OWNED_SAMPLED_RSS_LIMIT")
                need(max((ROOT / name).stat().st_size for name in ("native.stdout", "native.stderr")) <= 16 << 20,
                     "BOUNDED_NATIVE_LOGS")
                time.sleep(min(.25, clock.left(INSIDE)))
            rc = child.returncode
    except BaseException as exc:
        failure = safe_error("compute", exc)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            held = base.held_child.cleanup_held(child, anchor, min(time.time() + 15, run["epoch"] + 2080))
        except BaseException as exc:
            cleanup_errors.append(safe_error("held_cleanup", exc))
        try:
            tree = owned.cleanup(registry, ROOT / "resumed", grace=5)
        except BaseException as exc:
            cleanup_errors.append(safe_error("tree_cleanup", exc))
        finally:
            signal.signal(signal.SIGTERM, previous)
            owned.native_command = original_detector
        outcome = dict(request=REQUEST, step=step, boot_id=live_boot, owners=registry, resources=metrics,
                       native_returncode=rc, failure=failure, held_cleanup=held, tree_cleanup=tree,
                       cleanup_errors=cleanup_errors, cleanup_complete=bool(held.get("reaped") is True
                           and tree.get("owned_processes_remaining") == 0 and not cleanup_errors and child is not None))
        owner.put(ROOT / "native-outcome.json", outcome)
    return outcome


def read_terminal(args, owner, base, query=run_query):
    clock = base.contract.Clock(time.time())
    staged = original_and_stage(owner, clock, query)
    static_proof(owner)
    authority = ROOT / "authority"
    outcome = owner.document(ROOT / "keeper-outcome.json", args.outcome_sha, 2 << 20)
    dispatch, dispatch_pin = owner.nofollow(authority / "dispatch.json", 16 << 10, outcome["dispatch_SHA256"])
    run = owner.document(authority / "run.json", limit=16 << 10)
    data = json.loads(dispatch)
    need(data["correction_SHA256"] == outcome["correction_SHA256"] == run["original_accounting_correction_SHA256"]
         == CORRECTION_SHA and data["stage_SHA256"] == run["stage_SHA256"] == STAGE_SHA
         and run["original_gate_SHA256"] == outcome["original_gate_SHA256"] == GATE_SHA
         and dispatch_pin["SHA256"] == run["dispatch_SHA256"] and run["port"] == staged["port"]
         and data["preflight_SHA256"] == run["preflight_SHA256"] == PREFLIGHT_SHA
         and data["scope_SHA256"] == run["scope_SHA256"] == SCOPE_SHA
         and data["cold_cache_5358_SHA256"] == run["cold_cache_5358_SHA256"] == CACHE_RESULT_SHA,
         "INDEPENDENT_EXACT_CORRECTION_WORKER_AUTHORITY")
    pre = owner.document(authority / "pre.json", run["pre_SHA256"], 32 << 10)
    after = owner.document(authority / "post.json", limit=32 << 10)
    native = owner.document(ROOT / "native-outcome.json", limit=2 << 20)
    entry = owner.document(ROOT / "resumed/entry.json", limit=32 << 10)
    terminal = base.slurm_accounting.is_terminal
    pre_step, post_step = owner.physical(pre, run, "pre"), owner.physical(after, run, "post")
    steps = (pre_step, entry["step"], post_step)
    rows = accounting(clock, steps, query, since="2026-11-28T00:00:00")
    need(len(set(steps)) == 3 and len(rows) == 3, "INDEPENDENT_EXACT_THREE_NUMBERED_STEPS")
    exact = {row[0]: row for row in rows}
    sequence = []
    for step, role in zip(steps, ("pre", "gpu", "post")):
        row = exact[step]
        need(row[1] == LABEL + "-" + role and row[5] == NODE and role_resources(row, role == "gpu")
             and row[2:4] == ["COMPLETED", "0:0"], "INDEPENDENT_EXACT_PHASE_RESOURCES_AND_SUCCESS")
        sequence.extend((utc(row[7]), row_closed(row, terminal, time.time())))
    need(sequence == sorted(sequence) and outcome["release_permitted"] is True
         and native["cleanup_complete"] is True and native["native_returncode"] == 0
         and native["step"] == entry["step"] and entry["request"] == REQUEST and entry["stage_SHA256"] == STAGE_SHA
         and entry["pre_SHA256"] == run["pre_SHA256"] and sorted(entry["actual_visible_PCI"]) == pre["pci"],
         "EXACT_ACTUAL_OWNED_SUCCESS_AND_NO_CUSTODY_LEFT")
    cache_raw, cache_pin = owner.nofollow(ROOT / "resumed/private-cache-entry.json", 32 << 10)
    cache = json.loads(cache_raw)
    need(cache["request"] == REQUEST and cache["step"] == entry["step"] and cache["scratch_initially_cold"] is True
         and {"HF_HOME", "HF_DATASETS_CACHE", "MODELSCOPE_CACHE", "TMPDIR"} <= set(cache["environment_keys"])
         and set(cache["directories"]) == {"assets", "dl", "ds", "hf", "hub", "mod", "ms", "xdg"}
         and len({row["inode"] for row in cache["directories"].values()}) == 8
         and all(row["mode"] == 0o700 and row["device"] == cache["scratch"]["device"]
                 for row in cache["directories"].values()), "ACTUAL_GPU_STEP_PRE_IMPORT_CACHE_RECEIPT")
    ranks = []
    for rank in range(8):
        folder = ROOT / f"resumed/train/resume-witness/rank-{rank:02d}"
        ident, pins = owner.rank_result(folder, rank)
        raw, stamp = owner.nofollow(folder / "restored-before-RNG.json", 256 << 10)
        need(json.loads(raw)["restored_parameter_optimizer_scheduler_equal"] is True, "ACTUAL_NATIVE_FULL_STATE_RESTORE")
        ranks.append((ident, dict(**pins, restored_before_RNG_SHA256=stamp["SHA256"])))
    need(len({identity[0] for identity, _ in ranks}) == 8, "EIGHT_DISTINCT_RANK_PROCESSES")
    value = dict(request=REQUEST, passed=True, actual_updates=1, actual_forwards=32, rank_count=8,
                 stage_SHA256=STAGE_SHA, corrected_original_accounting_SHA256=CORRECTION_SHA,
                 keeper_outcome_SHA256=args.outcome_sha, preflight_SHA256=PREFLIGHT_SHA,
                 cold_cache_5358_SHA256=CACHE_RESULT_SHA, native_cache_entry_SHA256=cache_pin["SHA256"], exact_rows=[exact[step] for step in steps],
                 ranks={str(rank): ranks[rank][1] for rank in range(8)}, diagnostic_only=True,
                 recovery_qualified=False, formal17=False)
    owner.put(ROOT / "keeper-independent-terminal.json", value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    roles = parser.add_subparsers(dest="mode", required=True)
    for mode in ("start", "pre", "gpu", "post", "terminal"):
        item = roles.add_parser(mode)
        item.add_argument("--base", required=True, type=Path)
        item.add_argument("--manifest-sha", required=True)
        item.add_argument("--scope-file", required=True, type=Path)
        item.add_argument("--scope-sha", required=True)
        for name in {"start": ("grant", "grant-sha", "release"), "gpu": ("run-sha", "argv-sha"),
                     "post": ("gpu-row-sha",), "terminal": ("outcome-sha",)}.get(mode, ()):
            item.add_argument("--" + name, required=True, type=Path if name in ("grant", "release") else str)
    args = parser.parse_args()
    try:
        need(sys.platform == "linux" and os.geteuid() == UID, "EXACT_TARGET_PROJECT_UID")
        configure(args.scope_file, args.scope_sha)
        owner, base = load_sources(args.base, args.manifest_sha)
        if args.mode == "start":
            def interrupted(*_):
                raise TimeoutError("OWNED_KEEPER_INTERRUPTED")

            old = signal.signal(signal.SIGTERM, interrupted)
            try:
                result = run_once(args, owner, base)
            finally:
                signal.signal(signal.SIGTERM, old)
            value = {key: result[key] for key in ("request", "independent_post_clean", "release_permitted", "failure")}
            rc = 0 if result["failure"] is None and result["release_permitted"] else 2
        elif args.mode == "gpu":
            result = compute_gpu(args, owner, base)
            value = {key: result[key] for key in ("request", "step", "native_returncode", "cleanup_complete", "failure")}
            rc = 0 if result["native_returncode"] == 0 and result["cleanup_complete"] else 2
        elif args.mode == "terminal":
            result = read_terminal(args, owner, base)
            value = {key: result[key] for key in ("request", "passed", "actual_updates", "actual_forwards", "rank_count")}
            rc = 0
        else:
            value, rc = physical_role(args, owner, base), 0
        print(json.dumps(value, sort_keys=True, separators=(",", ":")), flush=True)
        return rc
    except Exception as exc:
        print(json.dumps(dict(request=REQUEST, passed=False, **safe_error(args.mode, exc))), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
