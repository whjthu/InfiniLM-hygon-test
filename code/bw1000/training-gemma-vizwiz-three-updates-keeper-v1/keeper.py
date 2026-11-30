"""One HOST keeper for the qualified VizWiz native three-update worker."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import stat
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace


HERE = Path(__file__).resolve().parent
R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
RESULTS = R / "results"
PARENT, NODE, UID = "1103606", "f13r1n12", 154459
HOST = "/usr/local/python3.12/bin/python3"
APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
ORIGINAL = RESULTS / "training-gemma-usgs72-fresh-initial-domain25-v1"
INPUT = RESULTS / "vizwiz-three-updates-input-binding-v1-6072-6073"
STAGE = RESULTS / "vizwiz-gpu-worker-preflight-4430f687e9fe495e86344586876b966c"
BASE = HERE / "base"
BASE_SHA = "a0ae36f5c810ee4294fda03be4c0cc340a52b413ceb2534d455c4441f81d37db"
COMPUTE_SHA = "7cc9ce5ac8db1fa62905201bd9759cc4706651aef0be8718087fdcec6cce6071"
INPUT_SHA = "f0c398942d8512e01053fde3a33818a6dba97d9e5c345855069eda3ee89680d5"
PREFLIGHT_SHA = "104296dfbeba60f8b45bb270cb0855acbfeaeac018eeb542477b66cea42f186c"
PROJECTION_SHA = "fd32f40acf5dc4b750e2f16aa542acf2dfe62cb5405bf6d3016852d65fa31aed"
INDEPENDENT_PREFLIGHT_SHA = "3a1db28111c92e63f10ddebad6a332c7f98495f87e1fe1d0970292e13902be38"
PREFLIGHT_ROW = ["1103606.6128", "vizwiz-gpu-worker-preflight-4430f687e9fe", "COMPLETED", "0:0",
                 "3", NODE, "cpu=4,mem=8G,node=1", "2026-11-30T12:24:11", "2026-11-30T12:24:14"]
COLUMNS = ["JobIDRaw", "JobName", "State", "ExitCode", "ElapsedRaw", "NodeList", "AllocTRES", "Start", "End"]
HEX = re.compile("[a-f0-9]{64}")
UUID = re.compile("[a-f0-9]{32}")
NUMBERED = re.compile(r"1103606\.(\d+)")
PCI = re.compile(r"[a-f0-9]{4}:[a-f0-9]{2}:[a-f0-9]{2}\.[0-7]")
ROLES = ("pre", "gpu", "post")
WHOLE, INSIDE = 2400, 1980
BOOTSTRAP = "import os,sys;assert sys.stdin.buffer.readline(4)==b'GO\\n';os.execv(sys.argv[1],sys.argv[1:])"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def proof_error(phase, exc):
    return dict(phase=phase, type=type(exc).__name__,
                reason=str(exc) if re.fullmatch("[A-Z0-9_]{1,120}", str(exc)) else None,
                message_SHA256=sha256(str(exc).encode("utf-8", errors="replace")).hexdigest())


def scope(request):
    need(UUID.fullmatch(request), "EXACT_VIZWIZ_REQUEST_UUID")
    return RESULTS / ("training-gemma-vizwiz-native-three-" + request)


def label(request):
    return "gemma-vizwiz-native-three-" + request[:12]


def stamp(value):
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def read(path, limit, signature=None, private=False):
    initial = path.lstat()
    need(path.is_absolute() and path.resolve(strict=True) == path and stat.S_ISREG(initial.st_mode)
         and 0 < initial.st_size <= limit, "EXACT_BOUNDED_CANONICAL_FILE")
    if private:
        need(initial.st_uid == UID and stat.S_IMODE(initial.st_mode) == 0o600, "EXACT_PRIVATE_OWNER_FILE")
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb") as stream:
        opened = os.fstat(stream.fileno())
        data = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
    need(stamp(initial) == stamp(opened) == stamp(after) == stamp(path.lstat()) and len(data) == initial.st_size
         and (signature is None or sha256(data).hexdigest() == signature), "EXACT_FILE_IDENTITY_AND_SHA")
    return data


def document(path, limit=65536, signature=None, private=False):
    def fields(items):
        value = dict(items)
        need(len(value) == len(items), "EXACT_UNIQUE_JSON_FIELDS")
        return value

    def reject(_):
        raise ValueError("EXACT_FINITE_JSON")
    return json.loads(read(path, limit, signature, private), object_pairs_hook=fields, parse_constant=reject)


def write(path, value):
    data = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(data).hexdigest()


def base_modules():
    members = document(BASE / "SOURCE_FILES.json", signature=BASE_SHA)["files"]
    modules = {}
    for name in ("contract", "held_child", "slurm_accounting", "owned_processes", "rss_monitor", "snapshot", "controller"):
        need(name not in sys.modules, "EXACT_UNLOADED_BASE_PROVIDER")
        path = BASE / (name + ".py")
        pin = members[path.name]
        source = read(path, pin["bytes"], pin["SHA256"])
        need(len(source) == pin["bytes"], "EXACT_BASE_PROVIDER_EXTENT")
        module = ModuleType(name)
        module.__file__ = str(path)
        sys.modules[name] = module
        exec(compile(source, str(path), "exec"), module.__dict__)
        modules[name] = module
    return SimpleNamespace(**modules)


def query(argv, clock):
    data = subprocess.check_output(argv, env=dict(os.environ, TZ="UTC", LC_ALL="C"),
                                   timeout=min(10, clock.left(WHOLE, 12)))
    need(len(data) <= 4 << 20, "BOUNDED_SCHEDULER_REPLY")
    return data.decode("utf-8", errors="strict").strip()


def accounting(clock, handles, command=query):
    raw = command(["sacct", "-n", "-P", "-j", ",".join(handles), "-S", "2026-11-30T00:00:00",
                   "-o", ",".join(COLUMNS).replace("JobName", "JobName%120")], clock)
    result = [line.split("|") for line in raw.splitlines() if line]
    need(all(len(row) == 9 for row in result), "EXACT_NINE_UTC_ACCOUNTING_FIELDS")
    return result


def fields(raw, split):
    pairs = [item.split("=", 1) for item in raw.split(split) if "=" in item]
    result = dict(pairs)
    need(len(result) == len(pairs), "EXACT_UNIQUE_SCHEDULER_FIELDS")
    return result


def tres(raw):
    result = fields(raw, ",")
    need(len(result) == len(raw.split(",")), "EXACT_COMPLETE_TRES_FIELDS")
    return result


def utc(text):
    need(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", text), "EXACT_UTC_TIME")
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


def end(row, terminal, now):
    need(type(row) is list and len(row) == 9 and all(type(v) is str for v in row) and
         NUMBERED.fullmatch(row[0]) and terminal(row) and row[4].isdigit() and
         0 < utc(row[7]) <= utc(row[8]) <= now + 1 and abs(utc(row[8]) - utc(row[7]) - int(row[4])) <= 1,
         "EXACT_NUMBERED_TERMINAL_UTC_INTERVAL")
    return utc(row[8])


def role_resources(row, gpu):
    actual = tres(row[6])
    if gpu:
        return actual in [dict(cpu="64", node="1", mem=mem, **{"gres/dcu": "8"}) for mem in ("224000M", "218.75G")]
    return actual in [dict(cpu="2", node="1", mem=mem) for mem in ("4096M", "4G")]


def preflight():
    result = document(STAGE / "result.json", signature=PREFLIGHT_SHA)
    expected = dict(passed=True, GPU_GO=False, actual_model_loads=0, actual_optimizer_updates=0,
                    input_binding_SHA256=INPUT_SHA, source_manifest_SHA256=COMPUTE_SHA,
                    verified_overlays=5, verified_source_media=12, verified_train_rows=800)
    need(result["request"] == "4430f687e9fe495e86344586876b966c" and result["label"] == PREFLIGHT_ROW[1]
         and result["rc"] == 0 and result["worker"] == expected, "EXACT_ACTUAL_6128_COMPUTE_PREFLIGHT")
    projection = document(STAGE / "framework-projection.json", signature=PROJECTION_SHA)
    need((projection["base_files"], projection["plugin_files"], projection["total"]) == (396, 5, 401),
         "EXACT_INSTALLED_401_FILE_FRAMEWORK")
    package = STAGE / "package"
    manifest = document(package / "SOURCE_FILES.json", signature=COMPUTE_SHA)
    need(set(manifest) == {"worker.py", "reduce.py", "private_cache.py", "snapshot.py", "MODEL_BINDING.json",
                          "continuous-plan.json"}, "EXACT_INSTALLED_SIX_COMPUTE_MEMBERS")
    for name, pin in manifest.items():
        source = read(package / name, pin["bytes"], pin["SHA256"])
        need(len(source) == pin["bytes"], "EXACT_INSTALLED_COMPUTE_MEMBER_BYTES")


def grant_gate(value, release_pin, manifest_sha, now):
    request = value["request"]
    scope(request)
    need(value["parent"] == PARENT and value["node"] == NODE and value["label"] == label(request) and
         value["input_binding_SHA256"] == INPUT_SHA and value["compute_manifest_SHA256"] == COMPUTE_SHA and
         value["preflight_result_SHA256"] == PREFLIGHT_SHA and
         value["independent_preflight_SHA256"] == INDEPENDENT_PREFLIGHT_SHA and
         value["holder_release_SHA256"] == release_pin and value["keeper_manifest_SHA256"] == manifest_sha and
         re.fullmatch("[a-f0-9]{40}", value["source_publication"]) and
         value["root_GO"] is value["ordinary_excluded"] is value["single_gpu_attempt"] is True and
         type(value["port"]) is int and 20000 <= value["port"] <= 60999 and value["port"] != 29932 and
         type(value["issued_epoch"]) in (int, float) and 0 <= now - value["issued_epoch"] <= 65 and
         value["valid_until"] >= now + WHOLE, "EXACT_CURRENT_ROOT_AUTHORITY")
    return request


def handoff(release, request, terminal, now, reader=document):
    wave, holder, pins = (release[key] for key in ("standby_request", "holder_row", "original_standby_SHA256"))
    closed = end(holder, terminal, now)
    need(release["request"] == request and release["parent"] == PARENT and release["node"] == NODE and
         release["independent_observer"] is True and UUID.fullmatch(wave) and
         set(pins) == {"submission", "expected", "worker", "terminal"} and all(HEX.fullmatch(p) for p in pins.values()) and
         holder[1] == f"training80-dcu-standby-{wave[:12]}-{NODE}" and
         holder[2:4] == ["COMPLETED", "0:0"] and {
             "cpu": "8", "gres/dcu": "8", "mem": "16G", "node": "1"} == tres(holder[6]) and holder[5] == NODE,
         "EXACT_OWNED_SYNTHETIC_EIGHT_DCU_TERMINAL")
    root = RESULTS / ("training80-dcu-standby-" + wave)
    paths = {"submission": root / "submission-receipt.json", **{name: root / NODE / (name + ".json")
                                                              for name in ("expected", "worker", "terminal")}}
    for path in paths.values():
        info = path.lstat() if reader is document else None
        need(info is None or (info.st_uid == UID and not stat.S_IMODE(info.st_mode) & 0o022),
             "EXACT_ORIGINAL_STANDBY_FILE_OWNER")
    submission, expected, worker, returned = (reader(paths[name], signature=pins[name])
                                              for name in ("submission", "expected", "worker", "terminal"))
    records = [item for item in submission["submit_records"] if item["node"] == NODE]
    seconds, pci = expected["seconds"], sorted(expected["pci"])
    need(submission["request"] == wave and submission["synthetic"] is True and len(records) == 1 and
         (records[0]["parent"], records[0]["label"], records[0]["worker_seconds"]) == (PARENT, holder[1], seconds) and
         (expected["request"], expected["node"], expected["parent"], expected["label"]) == (wave, NODE, PARENT, holder[1]) and
         (worker["node"], worker["step"], worker["synthetic"]) == (NODE, holder[0], True) and
         type(worker["worker_pid"]) is int and worker["worker_pid"] > 1 and
         len(pci) == len(set(pci)) == 8 and all(PCI.fullmatch(item) for item in pci) and sorted(worker["pci"]) == pci and
         (returned["node"], returned["step"], returned["state"]) == (NODE, holder[0], "WORKER_RETURNED") and
         type(seconds) is int and 120 <= seconds <= 10800 and
         utc(holder[7]) - 1 <= worker["epoch"] <= returned["epoch"] <= closed + 1,
         "EXACT_AUTHENTICATED_ORIGINAL_STANDBY_CHAIN")
    if release["kind"] == "EMPTY_AFTER_NATURAL_TERMINAL":
        need(release["no_incumbent_signal"] is True and "signal" not in release and
             worker["epoch"] + seconds <= returned["epoch"], "EXACT_FULL_NATURAL_STANDBY_BUDGET")
    else:
        signed = release["signal"]
        need(release["kind"] == "OBSERVED_OWNED_SYNTHETIC_RELEASE" and
             signed["authenticated_observer"] is True and signed["exclusive_once"] is True and
             HEX.fullmatch(signed["outcome_SHA256"]) and HEX.fullmatch(signed["live_witness_SHA256"]) and
             signed["step"] == holder[0] and signed["worker_PID"] == worker["worker_pid"] and
             signed["worker_SHA256"] == pins["worker"] and signed["signal"] == "TERM" and
             signed["returncode"] == 0 and worker["epoch"] <= signed["epoch"] <= returned["epoch"],
             "EXACT_PREVIOUS_AUTHENTICATED_OWNED_SIGNAL_CHAIN")
    return holder, pci


def hosts(value, clock, command):
    names = [value] if re.fullmatch("f[0-9]+r[0-9]+n[0-9]+", value) else (
        command(["scontrol", "show", "hostnames", value], clock).splitlines()
        if value not in ("", "Unknown", "(null)", "N/A", "None assigned") else [])
    need(names and all(re.fullmatch("f[0-9]+r[0-9]+n[0-9]+", name) for name in names), "EXACT_SCHEDULER_HOSTLIST")
    return set(names)


def census(clock, base, request, holder, allowed=(), command=query):
    job = command(["scontrol", "show", "job", PARENT, "-o"], clock).splitlines()
    need(len(job) == 1, "EXACT_PARENT_CONTROLLER")
    data = fields(job[0], " ")
    need(data["JobId"] == PARENT and data["JobState"] == "RUNNING" and data["UserId"].endswith(f"({UID})")
         and NODE in hosts(data["NodeList"], clock, command) and utc(data["EndTime"]) >= time.time() + clock.left(WHOLE),
         "EXACT_PARENT_UID_NODE_BUDGET")
    queue = command(["squeue", "--steps", "-h", "-j", PARENT, "-o", "%i|%N"], clock)
    for _, placement in base.contract.parse_step_membership(queue):
        need(NODE not in hosts(placement, clock, command), "LIVE_SQUEUE_NODE_OCCUPIED")
    control = command(["scontrol", "show", "step", PARENT, "--oneliner"], clock)
    for raw in control.splitlines():
        item = fields(raw, " ")
        if item["StepId"] in (PARENT + ".batch", PARENT + ".extern"):
            continue
        need(NUMBERED.fullmatch(item["StepId"]) and "NodeList" in item and "State" in item,
             "EXACT_NUMBERED_CONTROLLER_FIELDS")
        if NODE in hosts(item["NodeList"], clock, command):
            need(item["State"] in base.slurm_accounting.TERMINAL, "LIVE_SCONTROL_NODE_OCCUPIED")
    rows = accounting(clock, [PARENT], command)
    needed = [holder, PREFLIGHT_ROW, *allowed]
    need(len([row for row in rows if row[0] == PARENT and row[2] == "RUNNING"]) == 1 and
         all([candidate for candidate in rows if candidate[0] == row[0]] == [row] for row in needed),
         "EXACT_PARENT_RELEASE_PREFLIGHT_AND_PHASE_ACCOUNTING")
    threshold = int(NUMBERED.fullmatch(holder[0])[1])
    seen = set()
    for row in rows:
        numeric = NUMBERED.fullmatch(row[0])
        if numeric and int(numeric[1]) > threshold:
            need(row[0] not in seen, "EXACT_UNIQUE_NUMBERED_ACCOUNTING")
            seen.add(row[0])
            if NODE in hosts(row[5], clock, command) and row not in allowed:
                need(base.contract.allocated(row[6]) == 0, "LATER_GPU_REQUIRES_NEW_OWNED_RELEASE")
                end(row, base.slurm_accounting.is_terminal, time.time())
    for phase in ROLES:
        phase_label = label(request) + "-" + phase
        need([row for row in rows if row[1] == phase_label] ==
             [row for row in allowed if row[1] == phase_label], "EXCLUSIVE_PHASE_LABEL_ACCOUNTING")


def configure_controller(base, request, command=query):
    controller, contract = base.controller, base.contract
    contract.ROOT = controller.ROOT = scope(request)
    contract.LABEL = controller.LABEL = label(request)
    controller.REQUEST = request
    controller.COLUMNS = COLUMNS
    controller.rows = lambda clock: accounting(clock, [PARENT], command)
    def step_argv(phase, payload, seconds):
        argv = contract.step_argv(phase, payload, seconds)
        return [argv[0], "--threads=1", "--kill-on-bad-exit=1", *argv[1:]]
    controller.step_argv = step_argv
    return controller


@contextmanager
def lock():
    import fcntl
    path = RESULTS / ".training80-dcu-standby.lock"
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        need(stat.S_ISREG(info.st_mode) and info.st_uid == UID and stamp(info) == stamp(path.lstat()),
             "EXACT_SHARED_STANDBY_LOCK_INODE")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def step_of(gpu):
    step = os.environ.get("SLURM_JOB_ID", "") + "." + os.environ.get("SLURM_STEP_ID", "")
    need(os.geteuid() == UID and socket.gethostname().split(".")[0] == NODE and NUMBERED.fullmatch(step)
         and in_step(os.getpid(), step), "EXACT_UID_NODE_NUMBERED_CGROUP")
    if not gpu:
        need(os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)"), "EXACT_NO_GRES_PHYSICAL_ROLE")
    return step


def in_step(pid, step):
    needle = f"/job_{PARENT}/step_{step.rsplit('.', 1)[1]}/"
    return any(needle in line + "/" for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines())


def phase_check(result, request, role, terminal, require_ok=True):
    row = result["terminal"]["row"]
    end(row, terminal, time.time())
    need(row[5] == NODE and row[1] == label(request) + "-" + role and role_resources(row, role == "gpu") and
         result["srun_invoked"] is True and result["held"].get("reaped") is True,
         "EXACT_OWNED_ROLE_TERMINAL_AND_TRES")
    if require_ok:
        need(result["passed"] is True and row[2:4] == ["COMPLETED", "0:0"], "EXACT_SUCCESSFUL_ROLE")
    return row


def physical_ok(actual, request, role, row, port, pci, boot=None):
    need(actual["request_id"] == request and actual["phase"] == role and actual["step"] == row[0] and
         actual["node"] == NODE and actual["master_port"] == port and actual["master_port_available"] is True and
         actual["pci"] == pci and actual["full_fd_inventory_performed"] is True and actual["kfd_holder_count"] == 0 and
         (boot is None or actual["boot_id"] == boot), "EXACT_ZERO_GRES_BOOT_PCI_KFD_FD_PORT")


def verify_keeper(signature):
    members = document(HERE / "SOURCE_FILES.json", signature=signature)
    expected = {"keeper.py", "base/SOURCE_FILES.json",
                *("base/" + name + ".py" for name in ("contract", "held_child", "slurm_accounting",
                                                      "owned_processes", "rss_monitor", "snapshot", "controller"))}
    need(set(members) == expected, "EXACT_KEEPER_SOURCE_CLOSURE")
    for name, pin in members.items():
        need(len(read(HERE / name, pin["bytes"], pin["SHA256"])) == pin["bytes"], "EXACT_KEEPER_MEMBER_EXTENT")


def step_command(role, request, signature):
    return [HOST, "-I", "-S", "-B", str(HERE / "keeper.py"), role,
            "--request", request, "--manifest-sha", signature]


def mount_args(request, run_sha, pre_sha):
    root = scope(request)
    mounts = [(STAGE / "package", "/check", "ro"), (STAGE / "framework", "/vizwiz-framework", "ro"),
              (RESULTS / "training-vlm-swift-offline-runtime-v1", "/swift-runtime", "ro"),
              (RESULTS / "training-minicpm-hygon-processor-r2/cpu/runtime-site", "/minicpm-transformers", "ro"),
              (Path("/usr/local/hyhal"), "/opt/hyhal", "ro"),
              (root, str(root), "rw"), (root / "authority", str(root / "authority"), "ro")]
    fixed = [ORIGINAL / name for name in ("stage-complete.json", "fresh-framework-files.json",
                                          "structural-binding.json", "runtime-binding.json")]
    fixed += [RESULTS / "training-gemma-original-model-v1/gemma-3-4b-it", INPUT,
              R / "incoming/gemma-vizwiz-train-only-800-v1/train800-swift.jsonl"]
    receipt = document(INPUT / "input-binding.json", 16384, INPUT_SHA)
    fixed += [Path(receipt["config_fields"][key]) for key in ("vizwiz_native_arrow", "vizwiz_native_index")]
    fixed += [RESULTS / name / "data" for name in ("training-gemma-vizwiz-five-native-input-audit-v1",
                                                  "training-gemma-vizwiz-reviewed-train-native-v1")]
    mounts.extend((path, str(path), "ro") for path in fixed)
    argv = [APPTAINER, "exec", "--rocm", "--no-home", "--pwd", "/"]
    for source, target, mode in mounts:
        need(source.exists() and source.resolve(strict=True) == source, "EXACT_CANONICAL_DECLARED_MOUNT")
        argv.extend(("--bind", f"{source}:{target}:{mode}"))
    shell = ("set -euo pipefail; umask 077; ulimit -c 0; source /opt/dtk/env.sh; "
             "unset PYTHONPYCACHEPREFIX; export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1; "
             "export PYTHONPATH=/minicpm-transformers:/swift-runtime/site:/vizwiz-framework; exec ")
    shell += shlex.join(["/usr/bin/python3", "-B", "-u", "/check/worker.py", "run", "--manifest-sha", COMPUTE_SHA,
                         "--authority", str(root / "authority/authority.json"), "--authority-sha", run_sha,
                         "--pre", str(root / "authority/pre.json"), "--pre-sha", pre_sha])
    return [*argv, str(R / "containers/dtk26-sandbox-r1"), "/bin/bash", "--noprofile", "--norc", "-c", shell]


def remaining_in_step(base, step):
    rows = base.owned_processes.snapshot()
    pids = []
    for pid, row in rows.items():
        try:
            if row["state"] not in ("Z", "X") and in_step(pid, step):
                current = base.owned_processes.snapshot().get(pid)
                if current and current["startticks"] == row["startticks"] and current["state"] not in ("Z", "X"):
                    pids.append(pid)
        except (FileNotFoundError, ProcessLookupError):
            continue
    return sorted(pids)


def physical(args, base):
    step = step_of(False)
    root = scope(args.request)
    authority = root / "authority"
    dispatch = document(authority / "dispatch.json", private=True)
    need(dispatch["request"] == args.request and dispatch["keeper_manifest_SHA256"] == args.manifest_sha,
         "EXACT_PHYSICAL_ROLE_DISPATCH")
    base.snapshot.NODE = NODE
    seen = base.snapshot.snapshot(False)
    port = dispatch["port"]
    seen.update(request_id=args.request, phase=args.mode, master_port=port, master_port_available=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
        seen["master_port_available"] = True
    terminal = dispatch["holder_row"] if args.mode == "pre" else document(authority / "gpu-terminal.json", private=True)
    end(terminal, base.slurm_accounting.is_terminal, time.time())
    need(terminal[0] != step and terminal[5] == NODE, "EXACT_PRIOR_NUMBERED_STEP")
    seen["prior_terminal_step"] = terminal[0]
    seen["prior_terminal_live_PIDs"] = remaining_in_step(base, terminal[0])
    scratch = Path("/tmp") / ("vw3-" + args.request[:12])
    if args.mode == "pre":
        entries = [line.split(" - ", 1) for line in Path("/proc/self/mountinfo").read_text().splitlines()]
        candidates = [(parts[0].split()[4], parts[1].split()[0]) for parts in entries if len(parts) == 2
                      and parts[0].split()[4] in ("/", "/tmp")]
        need(candidates, "EXACT_TMP_MOUNT_PROVENANCE")
        longest = max(len(path) for path, _ in candidates)
        effective = [fstype for path, fstype in candidates if len(path) == longest]
        need(len(effective) == 1 and effective[0] in ("ext4", "xfs", "tmpfs"), "EXACT_NODE_LOCAL_SCRATCH_FS")
        seen["tmp_fstype"] = effective[0]
        seen["scratch_initially_absent"] = not os.path.lexists(scratch)
        # Characterize the host path without creating a probe or touching any old scratch.
        seen["tmp_canonical_directory"] = Path("/tmp").resolve(strict=True) == Path("/tmp") and Path("/tmp").is_dir()
        seen["tmp_writable"] = os.access("/tmp", os.W_OK | os.X_OK)
    else:
        outcome = root / "compute-outcome.json"
        seen["owned_registry_present"] = outcome.is_file()
        owned = document(outcome, 1 << 20, private=True) if outcome.is_file() else None
        seen["owned_tree_reaped"] = bool(owned and owned["request"] == args.request and owned["step"] == terminal[0] and
                                        owned["boot_id"] == seen["boot_id"] and owned["cleanup_complete"] is True)
        seen["scratch_retained"] = os.path.lexists(scratch)
        seen["owned_registry_live_PIDs"] = []
        if owned:
            current = base.owned_processes.snapshot()
            seen["owned_registry_live_PIDs"] = sorted(saved["PID"] for saved in owned["owners"].values()
                if (row := current.get(saved["PID"])) and row["startticks"] == saved["startticks"] and
                row["state"] not in ("Z", "X"))
    write(authority / (args.mode + ".json"), seen)
    physical_ok(seen, args.request, args.mode, [step], port, dispatch["pci"])
    need(not seen["prior_terminal_live_PIDs"], "EXACT_PREVIOUS_SCOPE_NO_LIVE_PROCESSES")
    if args.mode == "pre":
        need(seen["scratch_initially_absent"] and seen["tmp_canonical_directory"] and seen["tmp_writable"],
             "EXACT_PRIVATE_SCRATCH_PARENT_AND_UNUSED_PATH")
    else:
        need(not seen["owned_registry_live_PIDs"], "NO_LIVE_COMPUTE_REGISTRY_IDENTITIES")
    return seen


def compute(args, base):
    step = step_of(True)
    root = scope(args.request)
    authority = root / "authority"
    once = document(authority / "gpu-once.json", private=True)
    run_sha = once["authority_SHA256"]
    run = document(authority / "authority.json", signature=run_sha, private=True)
    pre = document(authority / "pre.json", signature=run["pre_SHA256"], private=True)
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    physical_ok(pre, args.request, "pre", [pre["step"]], run["port"], run["pci"], boot)
    clock = base.contract.Clock(run["epoch"])
    need(once["request"] == run["request"] == args.request and once["keeper_manifest_SHA256"] == args.manifest_sha
         and run["root_GO"] is True and pre["step"] != step
         and 0 <= time.monotonic_ns() - pre["monotonic_ns"] <= 45_000_000_000,
         "EXACT_GPU_ONCE_FRESH_PRE_BOOT")
    argv = mount_args(args.request, run_sha, run["pre_SHA256"])
    need(sha256(json.dumps(argv, sort_keys=True).encode()).hexdigest() == once["argv_SHA256"],
         "EXACT_GPU_COMMAND_RECONSTRUCTION")
    owner = base.owned_processes
    old_detector = owner.native_command
    rank_root = root / "native"
    registry, child, anchor, clean, tree, error, rc = {}, None, {}, {}, {}, [], None

    def exact_native(args_bytes, _):
        try:
            i = args_bytes.index(b"--output_dir")
            return args_bytes[i + 1] == os.fsencode(rank_root / "train") and b"gemma_vizwiz_three_updates_witness" in args_bytes
        except (ValueError, IndexError):
            return False

    def stop(*_):
        raise TimeoutError("OWNED_COMPUTE_STOP")

    wrapper = owner.snapshot()[os.getpid()]
    write(root / "compute-owner.json", dict(request=args.request, step=step, boot_id=boot,
                                           PID=os.getpid(), startticks=wrapper["startticks"]))
    owner.native_command = exact_native
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        with (root / "native.stdout").open("xb") as out, (root / "native.stderr").open("xb") as err:
            child = subprocess.Popen([HOST, "-I", "-S", "-B", "-c", BOOTSTRAP, *argv],
                                     stdin=subprocess.PIPE, stdout=out, stderr=err, start_new_session=True)
            anchor = dict(PID=child.pid, PGID=child.pid, start_new_session=True)
            held = owner.snapshot()[child.pid]
            need(held["PPID"] == os.getpid() and held["PGID"] == child.pid and in_step(child.pid, step),
                 "EXACT_HELD_CHILD_PID_STARTTICKS_AND_STEP")
            registry[child.pid] = {k: held[k] for k in ("PID", "PPID", "PGID", "startticks", "state")}
            write(root / "compute-held-child.json", registry[child.pid])
            child.stdin.write(b"GO\n")
            child.stdin.flush()
            child.stdin.close()
            metrics = dict(samples=0, sampled_group_peak_RSS_bytes=0, soft_limit_bytes=base.rss_monitor.RSS_SOFT_BYTES,
                           soft_limit_exceeded=False, hard_limit=False)
            while child.poll() is None:
                clock.left(INSIDE)
                owner.refresh(registry, rank_root)
                need(base.rss_monitor.sample_group_rss(registry, metrics), "OWNED_NATIVE_RSS_LIMIT")
                need(max((root / log).stat().st_size for log in ("native.stdout", "native.stderr")) <= 16 << 20,
                     "BOUNDED_NATIVE_LOGS")
                time.sleep(min(.25, clock.left(INSIDE)))
            rc = child.returncode
    except BaseException as exc:
        error.append(proof_error("compute", exc))
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            clean = base.held_child.cleanup_held(child, anchor, min(time.time() + 15, run["epoch"] + 2080))
        except BaseException as exc:
            error.append(proof_error("held_cleanup", exc))
        try:
            tree = owner.cleanup(registry, rank_root, grace=5)
        except BaseException as exc:
            error.append(proof_error("tree_cleanup", exc))
        finally:
            owner.native_command = old_detector
            signal.signal(signal.SIGTERM, previous)
    result = dict(request=args.request, step=step, boot_id=boot, native_returncode=rc, owners=registry,
                  error=error, held=clean, tree=tree, resources=locals().get("metrics"),
                  cleanup_complete=bool(child is not None and clean.get("reaped") is True and
                                        tree.get("owned_processes_remaining") == 0 and
                                        all(item["phase"] == "compute" for item in error)))
    write(root / "compute-outcome.json", result)
    return 0 if rc == 0 and not error and result["cleanup_complete"] else 2


def reducer(root, request, clock):
    entry = root / "native/entry.json"
    if not entry.is_file():
        return dict(attempted=False, GPU_witness_entry_absent=True)
    data = document(entry, private=True)
    need(data["request"] == request and HEX.fullmatch(data["config_SHA256"]), "EXACT_WORKER_ENTRY_AND_CONFIG")
    output = root / "terminal-reduction.json"
    argv = [HOST, "-I", "-S", "-B", str(STAGE / "package/reduce.py"), "--bundle", str(INPUT / "vlm-runtime"),
            "--config", str(root / "native/witness-config.json"), "--config-sha", data["config_SHA256"],
            "--request", request, "--witness", str(root / "native/train/continuous-witness"), "--output", str(output)]
    proc = subprocess.run(argv, capture_output=True, timeout=min(45, clock.left(WHOLE, 3)), check=False)
    raw = read(output, 2 << 20)
    result = json.loads(raw)
    need(result["request"] == request and result["planned_ranks"] == 8 and
         result["planned_forward_occurrences"] == 96 and result["planned_optimizer_boundaries"] == 3,
         "EXACT_REDUCTION_DENOMINATOR")
    return dict(attempted=True, returncode=proc.returncode, SHA256=sha256(raw).hexdigest(),
                native_training_contract_passed=proc.returncode == 0 and result["native_training_contract_passed"] is True)


def run(args, base):
    need(os.geteuid() == UID and "SLURM_STEP_ID" not in os.environ, "EXACT_PROJECT_HOST_KEEPER")
    release_raw = read(args.release, 65536, args.release_sha, private=True)
    release = document(args.release, signature=args.release_sha, private=True)
    grant = document(args.grant, signature=args.grant_sha, private=True)
    request = grant_gate(grant, args.release_sha, args.manifest_sha, time.time())
    root = scope(request)
    authority = root / "authority"
    terminal = base.slurm_accounting.is_terminal
    controller = configure_controller(base, request)
    # Static filesystem proof and exact argv reconstruction precede any resource role.
    preflight()
    roles, failures, evidence = {}, [], {}
    attempted, resolved_gpu, post_physical_clear = False, None, False
    with lock():
        clock = base.contract.Clock(time.time())
        holder, pci = handoff(release, request, terminal, time.time())
        census(clock, base, request, holder)
        grant_gate(grant, args.release_sha, args.manifest_sha, time.time())
        root.mkdir(mode=0o700)
        authority.mkdir(mode=0o700)
        with (authority / "holder-release.json").open("xb") as out:
            out.write(release_raw)
            out.flush()
            os.fsync(out.fileno())
        dispatch = dict(request=request, epoch=clock.epoch, port=grant["port"], holder_row=holder, pci=pci,
                        holder_release_SHA256=args.release_sha, keeper_manifest_SHA256=args.manifest_sha,
                        grant_SHA256=args.grant_sha, preflight_result_SHA256=PREFLIGHT_SHA)
        write(authority / "dispatch.json", dispatch)
        active = "pre"
        try:
            mount_args(request, "0"*64, "1"*64)
            roles[active] = controller.execute_step(active, step_command(active, request, args.manifest_sha), clock)
            row = phase_check(roles[active], request, active, terminal)
            path = authority / "pre.json"
            pre_raw = read(path, 32768, private=True)
            before = document(path, 32768, sha256(pre_raw).hexdigest(), private=True)
            physical_ok(before, request, "pre", row, grant["port"], pci)
            need(before["prior_terminal_step"] == holder[0] and before["prior_terminal_live_PIDs"] == [] and
                 before["scratch_initially_absent"] is True and before["tmp_fstype"] in ("ext4", "xfs", "tmpfs"),
                 "EXACT_PRE_AFTER_HOLDER_CLEAN")
            active = "gpu_admission"
            census(clock, base, request, holder, [row])
            grant_gate(grant, args.release_sha, args.manifest_sha, time.time())
            native = dict(request=request, parent=PARENT, node=NODE, root=str(root), root_GO=True,
                          ordinary_excluded=True, input_binding_SHA256=INPUT_SHA, source_manifest_SHA256=COMPUTE_SHA,
                          pre_SHA256=sha256(pre_raw).hexdigest(), holder_release_SHA256=args.release_sha,
                          port=grant["port"], epoch=clock.epoch, native_deadline=clock.epoch + INSIDE,
                          deadline=clock.epoch + WHOLE, boot_id=before["boot_id"], pci=pci)
            run_sha = write(authority / "authority.json", native)
            argv = mount_args(request, run_sha, native["pre_SHA256"])
            write(authority / "gpu-once.json", dict(request=request, authority_SHA256=run_sha,
                keeper_manifest_SHA256=args.manifest_sha,
                argv_SHA256=sha256(json.dumps(argv, sort_keys=True).encode()).hexdigest(), one_attempt=True))
            active = "gpu"
            attempted = True
            roles[active] = controller.execute_step(active, step_command(active, request, args.manifest_sha), clock)
        except BaseException as exc:
            failures.append(proof_error(active, exc))
        if attempted:
            try:
                # A real terminal permits post even after failed native science or controller error.
                observed = controller.one_row(label(request) + "-gpu", clock)
                end(observed, terminal, time.time())
                need(observed[5] == NODE and role_resources(observed, True), "EXACT_GPU_TERMINAL_NODE_AND_TRES")
                resolved_gpu = observed
                write(authority / "gpu-terminal.json", observed)
                roles["post"] = controller.execute_step("post", step_command("post", request, args.manifest_sha), clock)
                post_row = phase_check(roles["post"], request, "post", terminal)
                after = document(authority / "post.json", private=True)
                physical_ok(after, request, "post", post_row, grant["port"], pci, before["boot_id"])
                need(utc(observed[8]) <= utc(post_row[7]) and after["monotonic_ns"] > before["monotonic_ns"] and
                     after["prior_terminal_step"] == observed[0] and after["prior_terminal_live_PIDs"] == [] and
                     after["owned_registry_live_PIDs"] == [], "EXACT_INDEPENDENT_POST_CHRONOLOGY_AND_NO_LIVE_PID")
                post_physical_clear = True
                evidence["owned_tree_reaped"] = after["owned_tree_reaped"]
                evidence["private_scratch_retained"] = after["scratch_retained"]
            except BaseException as exc:
                failures.append(proof_error("post_or_gpu_terminal", exc))
        write(root / "dispatch-terminal.json", dict(request=request, roles=roles, failures=failures,
            GPU_attempted=attempted, GPU_terminal=resolved_gpu, independent_post_clear=post_physical_clear,
            post_evidence=evidence, independent_readback_required=True))
    try:
        evidence["reduction"] = reducer(root, request, clock)
    except BaseException as exc:
        failures.append(proof_error("reducer", exc))
    success = (not failures and resolved_gpu is not None and resolved_gpu[2:4] == ["COMPLETED", "0:0"] and
               post_physical_clear and evidence.get("owned_tree_reaped") is True and
               roles.get("gpu", {}).get("passed") is True and evidence.get("reduction", {}).get("native_training_contract_passed") is True)
    result = dict(request=request, passed=success, GPU_attempted=attempted, GPU_terminal=resolved_gpu,
                  failures=failures, independent_post_clear=post_physical_clear, evidence=evidence,
                  independent_readback_required=True, ranks_planned=8, forwards_planned=96, updates_planned=3,
                  checkpoint_claimed=False, effect_qualified=False)
    write(root / "keeper-outcome.json", result)
    return result


def readback(args, base):
    root = scope(args.request)
    original = document(root / "dispatch-terminal.json", 2 << 20, private=True)
    final = document(root / "keeper-outcome.json", 2 << 20, private=True)
    dispatch = document(root / "authority/dispatch.json", private=True)
    holder = dispatch["holder_row"]
    recorded = document(root / "authority/holder-release.json", signature=dispatch["holder_release_SHA256"], private=True)
    matched_holder, pci = handoff(recorded, args.request, base.slurm_accounting.is_terminal, time.time())
    need(matched_holder == holder and pci == dispatch["pci"], "INDEPENDENT_ORIGINAL_HOLDER_PROVENANCE")
    phases = {name: value["terminal"]["row"] for name, value in original["roles"].items()
              if value["terminal"]["terminal_visible"]}
    if original["GPU_terminal"] is not None:
        need(phases.get("gpu", original["GPU_terminal"]) == original["GPU_terminal"], "EXACT_GPU_TERMINAL_JOIN")
        phases["gpu"] = original["GPU_terminal"]
    clock = base.contract.Clock(time.time())
    wanted = [PREFLIGHT_ROW, holder, *phases.values()]
    observed = accounting(clock, [row[0] for row in wanted])
    need(sorted(wanted) == sorted(observed), "INDEPENDENT_EXACT_UTC_ACCOUNTING")
    for name, row in phases.items():
        end(row, base.slurm_accounting.is_terminal, time.time())
        need(row[1] == label(args.request) + "-" + name and row[5] == NODE and role_resources(row, name == "gpu"),
             "INDEPENDENT_EXACT_TERMINAL_STEP_RESOURCES")
    need(final["request"] == original["request"] == args.request and
         final["GPU_attempted"] == original["GPU_attempted"] and final["GPU_terminal"] == original["GPU_terminal"] and
         final["independent_post_clear"] == original["independent_post_clear"], "INDEPENDENT_EXACT_OUTCOME_JOIN")
    if final["independent_post_clear"]:
        before = document(root / "authority/pre.json", private=True)
        after = document(root / "authority/post.json", private=True)
        physical_ok(after, args.request, "post", phases["post"], before["master_port"], before["pci"], before["boot_id"])
        need(phases["post"][2:4] == ["COMPLETED", "0:0"] and phases["gpu"][0] == after["prior_terminal_step"]
             and utc(phases["gpu"][8]) <= utc(phases["post"][7]) and after["prior_terminal_live_PIDs"] == []
             and after["owned_registry_live_PIDs"] == [], "INDEPENDENT_POST_RECOMPUTED_CLEAN")
    if "reduction" in final["evidence"] and final["evidence"]["reduction"]["attempted"]:
        reduced = document(root / "terminal-reduction.json", 2 << 20,
                           final["evidence"]["reduction"]["SHA256"], private=True)
        need(reduced["request"] == args.request and reduced["planned_ranks"] == 8 and
             reduced["planned_forward_occurrences"] == 96 and reduced["planned_optimizer_boundaries"] == 3 and
             (not final["passed"] or reduced["native_training_contract_passed"] is True),
             "INDEPENDENT_REHASHED_NATIVE_REDUCTION_DENOMINATOR")
    return dict(request=args.request, exact_accounting=phases, GPU_attempted=final["GPU_attempted"],
                independent_post_clear=final["independent_post_clear"], native_training_contract_passed=final["passed"],
                unknown_gpu_terminal=final["GPU_attempted"] and "gpu" not in phases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("verify-stage", "run", "pre", "gpu", "post", "readback"):
        child = modes.add_parser(name)
        child.add_argument("--manifest-sha", required=True)
        if name in ("pre", "gpu", "post", "readback"):
            child.add_argument("--request", required=True)
        if name == "run":
            for name in ("grant", "release"):
                child.add_argument("--" + name, required=True, type=Path)
                child.add_argument("--" + name + "-sha", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    verify_keeper(args.manifest_sha)
    if args.mode == "verify-stage":
        preflight()
        print(json.dumps(dict(passed=True, GPU_GO=False, preflight_SHA256=PREFLIGHT_SHA,
                              source_manifest_SHA256=COMPUTE_SHA), sort_keys=True))
        return 0
    base = base_modules()
    if args.mode == "gpu":
        return compute(args, base)
    if args.mode == "run":
        result = run(args, base)
    elif args.mode == "readback":
        result = readback(args, base)
    else:
        result = physical(args, base)
        result = dict(phase=args.mode, step=result["step"], read_only_resources=True)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if args.mode != "run" or result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
