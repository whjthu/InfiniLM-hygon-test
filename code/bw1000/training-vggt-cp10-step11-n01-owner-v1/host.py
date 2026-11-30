"""Pinned n01 VGGT CP10→11 owner, original pre/post and independent CPU command."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import shlex
import socket
import stat
import subprocess
import sys
import time


R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
RESULTS = R / "results"
OLD = RESULTS / "training-vggt-tum-eight-pairs25-recovery-v2"
HERE = Path(__file__).resolve().parent
HOST = "/usr/local/python3.12/bin/python3"
APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
PARENT, NODE, UID = "1103606", "f13r1n01", 154459
STEP = re.compile(r"1103606\.[0-9]+")
HEX = re.compile("[0-9a-f]{64}")
UUID = re.compile("[0-9a-f]{32}")
COLUMNS = "JobIDRaw,JobName%120,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End"
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED"}
MEMBERS = {"host.py", "probe.py", *("src/" + name for name in (
    "owner.py", "launch.py", "resume_bindings.py", "data_contract.py", "domain_overlay.py", "tum_vggt_pair.py",
    "UPSTREAM_FILES.json", "held_child.py", "slurm_accounting.py", "snapshot.py", "assigned_kfd.py")),
    *("pair/" + name for name in ("worker.py", "experiment.py", "read_cp11.py", "resume_bindings.py"))}


def need(valid, reason):
    if not valid:
        raise ValueError(reason)


def wire(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def put(path, value, *, raw=False):
    body = value if raw else wire(value)
    with path.open("xb") as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(body).hexdigest()


def read(path, digest=None, ceiling=128 << 10):
    need(path.resolve(strict=True) == path and stat.S_ISREG(path.lstat().st_mode), "EXACT_CANONICAL_SCOPE_MEMBER")
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)), "rb") as stream:
        a = os.fstat(stream.fileno())
        need(0 < a.st_size <= ceiling, "EXACT_SOURCE_BYTE_BOUND")
        raw = stream.read(ceiling + 1)
        b = os.fstat(stream.fileno())
    key = lambda p: (p.st_dev, p.st_ino, p.st_size, p.st_mtime_ns, p.st_ctime_ns)
    need(key(a) == key(b) and len(raw) == a.st_size and (digest is None or sha256(raw).hexdigest() == digest),
         "EXACT_SCOPE_BYTES")
    return raw


def doc(path, digest=None):
    return json.loads(read(path, digest))


def label(request, role=None):
    need(UUID.fullmatch(request) and request not in {"534f7252409b485b96b2eac727ef0382",
         "d7ff76e21b8248efbc8b0a9830c8344c", "0831ac2394cb4a56b9386c3fda0d8235",
         "336ad92753d149f491c0cd447e9377fc"}, "EXACT_NEW_STEP11_REQUEST")
    return "vggt-cp10-step11-n01-" + request[:12] + ("-" + role if role else "")


def path_for(request):
    return RESULTS / label(request)


def source(root, pin):
    manifest = doc(root / "SOURCE_FILES.json", pin)
    need(set(manifest) == MEMBERS, "EXACT_17_SOURCE_MEMBERS")
    files = {name: read(root / name, stamp["SHA256"]) for name, stamp in manifest.items()}
    need(all(len(body) == manifest[name]["bytes"] for name, body in files.items()), "EXACT_SOURCE_EXTENTS")
    return files


def q(*argv):
    process = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, timeout=8, check=True,
                             env={**os.environ, "TZ": "UTC", "LC_ALL": "C", "SLURM_TIME_FORMAT": "standard"})
    need(len(process.stdout) <= 2 << 20, "BOUNDED_UTC_SCHEDULER_RESPONSE")
    return process.stdout.decode().splitlines()


def rows(qry, handle=PARENT):
    got = [line.split("|") for line in qry("sacct", "-j", handle, "-nP", "-S", "2026-11-20T00:00:00", "-o", COLUMNS)]
    need(all(len(row) == 9 for row in got), "EXACT_NINE_COLUMN_UTC")
    return got


def selection(listing, column, value):
    result = [row for row in listing if row[column] == value]
    need(len(result) <= 1, "EXACT_UNIQUE_ACCOUNTING_ROW")
    return result[0] if result else None


def boot_format(value):
    return re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", value)


def history(old, qry):
    from resume_bindings import PRIOR_N19_ROWS, PREVIOUS_FAILED_LABEL, PREVIOUS_V2_FAILED_LABEL

    all_rows = rows(qry)
    for base in (PREVIOUS_FAILED_LABEL, PREVIOUS_V2_FAILED_LABEL):
        need(all(selection(all_rows, 1, base + "-" + phase) is None for phase in ("pre", "gpu", "post")),
             "V1_OR_V2_NO_ALLOCATIONS_CHANGED")
    for phase, number in (("pre", 1317), ("gpu", 1318), ("post", 1319)):
        row = selection(rows(qry, f"{PARENT}.{number}"), 0, f"{PARENT}.{number}")
        need(row and row[1:4] == [OLD.name + "-" + phase, "COMPLETED", "0:0"]
             and row[5] == "f13r4n09" and old.resources(row, phase), "EXACT_ORIGINAL_1318_THREE_ROLES")
    for prior in PRIOR_N19_ROWS:
        row = selection(rows(qry, prior[0]), 0, prior[0])
        need(row and row[:7] == prior, "EXACT_ORIGINAL_3204_3205_N19_C0")
    for phase, number in (("pre", 3492), ("gpu", 3493), ("post", 3494)):
        row = selection(rows(qry, f"{PARENT}.{number}"), 0, f"{PARENT}.{number}")
        need(row and row[1:4] == ["training-vggt-r45-original1318-resume10-n19-v3-" + phase, "COMPLETED", "0:0"]
             and row[5] == "f13r1n19" and old.resources(row, phase), "EXACT_3493_PRE_GPU_POST")
    return dict(prior_required_checks=7, original_3493_roles=3)


def ancestor(root, request):
    sys.path.insert(0, str(root / "src"))
    import owner as old
    import launch

    need(Path(old.__file__) == root / "src/owner.py" and Path(launch.__file__) == root / "src/launch.py",
         "EXACT_ACTIVE_3493_OWNER_HELPERS")
    old.NODE, old.LABEL, old.REQUEST = NODE, label(request), request
    launch.NODE, launch.LABEL = NODE, label(request)
    origin = launch.srun_command

    def local_srun(phase, call, wall):
        argv = origin(phase, call, wall)
        return [argv[0], "--threads=1", "--chdir=/", *argv[1:]]

    launch.srun_command = local_srun

    def lookup(name, deadline=None):
        if deadline is not None:
            need(time.time() < deadline, "BOUNDED_PHASE_ACCOUNTING")
        row = selection(rows(q), 1, name)
        return row[:7] if row else None

    old.accounting = lookup
    old.query = q
    return old


def stage(request, mf):
    inp = source(HERE, mf)
    original = ancestor(HERE, request)
    checked = original.stage_check(HERE)
    need(checked["passed"] is True, "EXACT_ORIGINAL_STAGE_INPUTS")
    from resume_bindings import CP_BYTES, CP_SHA, pinned

    checkpoint = OLD / "arms/continuous/train/checkpoint-10.pt"
    need(pinned(checkpoint, CP_SHA, CP_BYTES, CP_BYTES, stream=True) == CP_SHA, "EXACT_ORIGINAL_ROUND44_CP10_BYTES")
    root = path_for(request)
    root.mkdir(mode=0o700)
    for name, body in {**inp, "SOURCE_FILES.json": read(HERE / "SOURCE_FILES.json", mf)}.items():
        path = root / name
        path.parent.mkdir(exist_ok=True)
        put(path, body, raw=True)
    for name in ("output", "gate", "pre-input"):
        (root / name).mkdir(mode=0o700)
    staged = dict(request=request, node=NODE, parent=PARENT, source_manifest_SHA256=mf, CP10_SHA256=CP_SHA,
                  training_GO=False, planned_updates=2, ancestor_assets=checked)
    return dict(staged, stage_SHA256=put(root / "stage.json", staged))


def placed(authority, release, request, now):
    holder = release["row"]
    roster = release["pci"]
    need(release["request"] == authority["request"] == request and release["node"] == authority["node"] == NODE
         and release["parent"] == authority["parent"] == PARENT and holder[0] == "1103606.6342"
         and re.fullmatch("training80-dcu-standby-[0-9a-f]{12}-" + NODE, holder[1])
         and holder[2:4] == ["COMPLETED", "0:0"] and holder[5] == NODE
         and set(holder[6].split(",")) == {"cpu=8", "mem=16G", "gres/dcu=8", "node=1"} and len(holder[6].split(",")) == 4
         and release["owned_worker_returned"] is release["independent_clean_post"] is True
         and HEX.fullmatch(release["source_SHA256"]) and boot_format(release["boot"])
         and len(roster) == 8 and sorted(set(roster)) == roster
         and all(re.fullmatch(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", k) for k in roster),
         "EXACT_6342_TERMINAL_CUSTODY_AND_N01_PHYSICAL_RELEASE")
    need(authority["root_GO"] is authority["ordinary_exclusion_until_post"] is True
         and type(authority["port"]) is int and 20000 <= authority["port"] <= 60999
         and 0 <= now - authority["issued_epoch"] <= 60
         and 300 < authority["valid_through_epoch"] - now <= 1800, "EXACT_FRESH_N01_ROOT_AUTHORITY")


def active_step(old, request, role):
    job, number = (os.environ.get(name, "") for name in ("SLURM_JOB_ID", "SLURM_STEP_ID"))
    step = job + "." + number
    need(STEP.fullmatch(step) and os.geteuid() == UID and socket.gethostname().split(".")[0] == NODE
         and re.search(rf"/job_{job}(?:\.scope)?/step_{number}(?:\.scope)?(?:/|$)",
                       Path("/proc/self/cgroup").read_text(), re.MULTILINE), "EXACT_N01_NUMBERED_CGROUP")
    items = [old.fields(line) for line in q("scontrol", "show", "step", step, "--oneliner")]
    exact = [entry for entry in items if entry.get("StepId") == step]
    item, = exact
    need(item.get("Name", item.get("JobName")) == label(request, role) and item["State"] == "RUNNING"
         and item["NodeList"] == NODE and old.resources([None] * 6 + [item.get("TRES", item.get("AllocTRES", ""))], role),
         "EXACT_CURRENT_ROLE_RESOURCES")
    need(os.environ.get("SLURM_STEP_GPUS", "").isdigit() if role == "gpu" else
         os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)"), "EXACT_ACTION_DEVICE_ENVELOPE")
    return step


def port_free(port):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))


def snapshot(old, root, step, scope):
    capture = io.StringIO()
    with redirect_stdout(capture):
        old.host_snapshot(root)
    observed = json.loads(capture.getvalue())
    port_free(scope["port"])
    need(observed["step"] == step and observed["node"] == NODE and observed["boot_id"] == scope["boot"]
         and observed["pci"] == scope["roster"] and observed["kfd_holder_count"] == 0
         and observed["full_fd_inventory_performed"] is observed["actual_host_numeric_cgroup"] is True,
         "EXACT_REAL_BOOT_PCI_CGROUP_FD_AND_PORT")
    return dict(observed, request=scope["request"], port_clear=True)


def remaining(gpu_step):
    number = gpu_step.split(".")[-1]
    path = re.compile(rf"/job_{PARENT}(?:\.scope)?/step_{number}(?:\.scope)?(?:/|$)")
    live = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            if proc.stat().st_uid == UID and path.search((proc / "cgroup").read_text()) and (
                    (proc / "stat").read_text().rsplit(") ", 1)[1].split()[0] not in {"Z", "X"}):
                live.append(proc.name)
        except (FileNotFoundError, ProcessLookupError):
            continue
    return live


def container(root, run, *, extra=(), cpu=False):
    sources = ((root / "pair", "/step11-source", "ro"), (root / "src", "/ancestor", "ro"),
               (root / "probe.py", "/owner-probe.py", "ro"), (OLD / "framework", "/pilot/framework", "ro"),
               (OLD / "arms/continuous", "/reference", "ro"),
               (RESULTS / "training-t06-sdxl-runtime-v1", "/training-runtime", "ro"),
               (Path("/opt/hyhal"), "/opt/hyhal", "ro"), *extra)
    args = [APPTAINER, "exec", "--no-home", "--pwd", "/"]
    for source_path, dest, mode in sources:
        args += ["--bind", f"{source_path.as_posix()}:{dest}:{mode}"]
    shell = ("set -euo pipefail; ulimit -c 0; source /opt/dtk/env.sh >&2; "
             "export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 "
             "HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
             "PYTHONPATH=/training-runtime/site:/pilot/framework/generation/src:/pilot/framework; "
             + ("export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''; " if cpu else "")
             + "exec " + shlex.join(["python3", "-B", "-u", *run]))
    return [*args, str(R / "containers/dtk26-sandbox-r1"), "/bin/bash", "--noprofile", "--norc", "-c", shell]


def group_work(argv, root, deadline):
    from held_child import cleanup_held
    with (root / "pair-native.log").open("xb") as log:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 cwd="/", start_new_session=True)
        anchor = dict(PID=child.pid, PGID=child.pid, start_new_session=True)
        rc = None
        try:
            rc = child.wait(timeout=max(1, deadline - time.time()))
        finally:
            held = cleanup_held(child, anchor, time.time() + 12)
            put(root / "inner-child.json", dict(rc=rc, held=held))
    need(rc == 0 and held.get("reaped") is True, "EXACT_PAIRED_GPU_AND_OWNED_TREE_RETURN")


def run_gpu(old, root, request, step, scope):
    before = doc(root / "pre-input/before.json")
    snapshot(old, root, step, scope)
    need(before["step"] != step and 0 <= time.monotonic_ns() - before["monotonic_ns"] <= 45_000_000_000,
         "EXACT_FRESH_N01_PRE_STEP")
    pre_sha = sha256(read(root / "pre-input/before.json")).hexdigest()
    evidence = subprocess.run(container(root, ["/owner-probe.py", pre_sha],
                              extra=((root / "pre-input", "/pre", "ro"),)),
                              stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=20, cwd="/")
    lines = evidence.stdout.splitlines()
    prefix = b"VGGT_N01_ASSIGNMENT "
    need(0 < len(evidence.stdout) <= 16384 and sum(line.startswith(prefix) for line in lines) == 1
         and lines[-1].startswith(prefix), "EXACT_ONE_NATIVE_ASSIGNMENT_RESULT")
    actual = json.loads(lines[-1][len(prefix):])
    need(actual["step"] == step and actual["boot"] == scope["boot"] and actual["roster"] == scope["roster"]
         and actual["pci"] in actual["roster"], "EXACT_FRESH_ASSIGNED_HIP_AND_HOST_ROSTER")
    put(root / "device.json", dict(actual, request=request))
    deadline = min(scope["deadline"] - 90, scope["epoch"] + 1180)
    prepared = {key: actual[key] for key in ("step", "boot", "roster", "pci")}
    prepared.update(request=request, node=NODE, parent=PARENT, epoch=scope["epoch"], deadline=deadline)
    pin = put(root / "gate/assignment.json", prepared)
    data = ((OLD / "data", "/pilot/data", "ro"), (old.WEIGHTS, "/weights", "ro"),
            (old.UPSTREAM, "/vggt-source", "ro"), (root / "gate", "/gate", "ro"), (root / "output", "/output", "rw"))
    argv = container(root, ["/step11-source/worker.py", "--arm", "pair", "--request", request,
                     "--placement", "/gate/assignment.json", "--placement-sha", pin,
                     "--output", "/output/vggt-cp10-step11-" + request], extra=data)
    group_work(argv, root, deadline - 28)


def compute(root, old, args):
    role = args.mode.split("-")[1]
    step = active_step(old, args.request, role)
    scope = doc(root / "intent.json", args.intent_sha)
    need(scope["request"] == args.request and scope["node"] == NODE and scope["epoch"] <= time.time() < scope["deadline"],
         "EXACT_LIVE_PHASE_INTENT")
    phase = doc(root / (role + "-step-intent.json"))
    need(phase["request"] == args.request, "EXACT_SAME_ROLE_DECLARATION")
    if role == "gpu":
        return run_gpu(old, root, args.request, step, scope)
    actual = snapshot(old, root, step, scope)
    if role == "post":
        seen = doc(root / "gpu-row.json")
        live = selection(rows(q, seen[0]), 0, seen[0])
        need(live == seen and seen[2] in TERMINAL and seen[1] == label(args.request, "gpu") and not remaining(seen[0]),
             "EXACT_TERMINAL_GPU_AND_OWNED_PIDS_GONE")
        actual["GPU_step"] = seen[0]
    put(root / ("pre-input/before.json" if role == "pre" else "after.json"), actual)


def result_root(request):
    return path_for(request) / "output" / ("vggt-cp10-step11-" + request)


def start(root, old, args):
    import fcntl
    from contextlib import ExitStack

    need(os.geteuid() == UID and not os.environ.get("SLURM_STEP_ID"), "EXACT_PROJECT_LOGIN_OWNER")
    staged = doc(root / "stage.json", args.stage_sha)
    need(staged["request"] == args.request and staged["source_manifest_SHA256"] == args.manifest_sha
         and staged["node"] == NODE and staged["training_GO"] is False, "EXACT_DISABLED_STAGE_BINDING")
    authority = doc(args.authority, args.authority_sha)
    release = doc(args.release, args.release_sha)
    need(authority["stage_SHA256"] == args.stage_sha and authority["source_manifest_SHA256"] == args.manifest_sha
         and authority["release_SHA256"] == args.release_sha, "EXACT_ROOT_STAGE_RELEASE_PINS")
    placed(authority, release, args.request, time.time())
    assets = old.stage_check(root)
    need(assets["passed"] is True, "EXACT_NATIVE_ASSETS_BEFORE_DEPLOYMENT")
    history_report = history(old, q)
    holder = release["row"]
    stages, failure, attempted = {}, None, False
    all_roles = ("pre", "gpu", "post")
    deadline = authority["valid_through_epoch"]
    started = time.time()

    def step(role, *, unlock=None):
        argv = [HOST, "-I", "-S", "-B", str(root / "host.py"), "compute-" + role, "--request", args.request,
                "--manifest-sha", args.manifest_sha, "--intent-sha", intent_pin]
        return old.step(root, role, argv, deadline, unlock)

    def lock(stack):
        path = RESULTS / ".training80-dcu-standby.lock"
        stream = stack.enter_context(os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), "rb"))
        a, b = os.fstat(stream.fileno()), path.lstat()
        need(stat.S_ISREG(a.st_mode) and a.st_uid == UID and (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino),
             "EXACT_SHARED_FLOCK_OWNER")
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def clear(history_check=False):
        old.dual_clear(authority)
        listing = rows(q)
        if history_check:
            need(selection(rows(q, holder[0]), 0, holder[0]) == holder, "EXACT_FRESH_6342_TERMINAL")
        for row in listing:
            if STEP.fullmatch(row[0]) and row[5] == NODE and int(row[0].split(".")[-1]) > 6342:
                need(row[2] in TERMINAL and not any(key.startswith("gres/") for key in row[6].split(",")),
                     "N01_NEW_UNATTESTED_START_OR_ACCOUNTING_CONFLICT")

    try:
        with ExitStack() as stack:
            lock(stack)
            clear(history_check=True)
            placed(authority, release, args.request, time.time())
            need(all(selection(rows(q), 1, label(args.request, role)) is None for role in all_roles),
                 "NO_REPLAY_OF_ANY_NUMBERED_ROLE")
            intent_pin = put(root / "intent.json", dict(request=args.request, node=NODE, parent=PARENT, epoch=started,
                deadline=deadline, port=authority["port"], boot=release["boot"], roster=release["pci"],
                release_SHA256=args.release_sha, root_authority_SHA256=args.authority_sha, history=history_report))
            stages["pre"] = step("pre")
            pre = doc(root / "pre-input/before.json")
            need(stages["pre"]["passed"] and pre["step"] == stages["pre"]["row"][0]
                 and pre["request"] == args.request and pre["port_clear"], "EXACT_INDEPENDENT_N01_PRE")
            clear()
            attempted = True
            stages["gpu"] = step("gpu", unlock=stack.close)
    except Exception as error:
        failure = dict(type=type(error).__name__, message_SHA256=sha256(str(error).encode()).hexdigest())
        if not (root / "intent.json").is_file():
            raise
    if attempted:
        try:
            gpu = selection(rows(q), 1, label(args.request, "gpu"))
            need(gpu and gpu[2] in TERMINAL and gpu[5] == NODE and old.resources(gpu, "gpu"), "UNKNOWN_GPU_NO_REPLAY")
            with ExitStack() as stack:
                lock(stack)
                old.dual_clear(authority)
                put(root / "gpu-row.json", gpu)
                stages["post"] = step("post")
        except Exception as error:
            failure = dict(prior=failure, phase="post", type=type(error).__name__,
                           message_SHA256=sha256(str(error).encode()).hexdigest())
    path = result_root(args.request) / "pair-result.json"
    verdict = dict(request=args.request, stages=stages, failure=failure, GPU_attempted=attempted, planned_updates=2,
                   pair_result_SHA256=sha256(read(path)).hexdigest() if path.is_file() else None, no_replay=True)
    pin = put(root / "outcome.json", verdict)
    return dict(verdict, outcome_SHA256=pin)


def utc(text):
    dt = datetime.fromisoformat(text)
    return dt.replace(tzinfo=timezone.utc).timestamp()


def independent(root, old, args):
    original = doc(root / "outcome.json", args.outcome_sha)
    scope = doc(root / "intent.json")
    need(original["request"] == scope["request"] == args.request and original["planned_updates"] == 2,
         "EXACT_NEW_OWNER_OUTCOME")
    accounted = {}
    for role in ("pre", "gpu", "post"):
        stored = original["stages"].get(role, {}).get("row")
        if stored is None:
            continue
        row = selection(rows(q, stored[0]), 0, stored[0])
        need(row and row[:7] == stored and row[1] == label(args.request, role) and row[5] == NODE
             and row[2] in TERMINAL and old.resources(row, role)
             and scope["epoch"] - 1 <= utc(row[7]) <= utc(row[8]) <= scope["deadline"] + 1,
             "EXACT_INDEPENDENT_NUMBERED_ROLE_TERMINAL")
        accounted[role] = row
    report = dict(request=args.request, accounted=accounted, exact_clean_post=False, planned_updates=2,
                  actual_updates=None, no_replay=True)
    if set(accounted) != {"pre", "gpu", "post"}:
        return report
    pre, gpu, post = (accounted[k] for k in ("pre", "gpu", "post"))
    before = doc(root / "pre-input/before.json")
    after = doc(root / "after.json")
    need(pre[2:4] == post[2:4] == ["COMPLETED", "0:0"] and utc(pre[8]) <= utc(gpu[7]) <= utc(gpu[8]) <= utc(post[7])
         and before["request"] == after["request"] == args.request and before["node"] == after["node"] == NODE
         and before["step"] == pre[0] and after["step"] == post[0] and after["GPU_step"] == gpu[0]
         and before["boot_id"] == after["boot_id"] == scope["boot"] and before["pci"] == after["pci"] == scope["roster"]
         and all(p["port_clear"] and p["full_fd_inventory_performed"] and p["kfd_holder_count"] == 0
                 for p in (before, after)), "EXACT_INDEPENDENT_OWNED_N01_POST")
    report["exact_clean_post"] = True
    pin = original["pair_result_SHA256"]
    if pin is not None:
        value = doc(result_root(args.request) / "pair-result.json", pin)
        device = doc(root / "device.json")
        need(value["request"] == device["request"] == args.request and value["step"] == device["step"] == gpu[0]
             and value["planned_updates"] == 2 and device["pci"] in scope["roster"],
             "EXACT_PAIR_RESULT_AND_NATIVE_DEVICE_IDENTITY")
        report.update(actual_updates=value["actual_updates"], pair_result_SHA256=pin,
                      pair_qualified=value["qualified"], actual_assigned_PCI=device["pci"])
    return report


def reader_command(root, independent_result, args):
    need(independent_result["exact_clean_post"] is True and independent_result.get("pair_result_SHA256")
         and args.cpu_request != args.request and UUID.fullmatch(args.cpu_request), "EXACT_CLEAN_PAIR_FOR_ZERO_GRES_QA")
    label_cpu = label(args.cpu_request, "cpu")
    need(selection(rows(q), 1, label_cpu) is None, "NO_REPLAY_OF_INDEPENDENT_CPU_LABEL")
    # Read-only command preparation. Root must independently check current CPU admission.
    payload = container(root, ["/step11-source/read_cp11.py", "--request", args.request,
                               "--pair-result-sha", independent_result["pair_result_SHA256"]],
                        extra=((result_root(args.request), "/readback", "ro"),), cpu=True)
    return dict(independent_result, cpu_request=args.cpu_request, CPU=4, memory_MiB=49152, DCU=0,
                requires_fresh_CPU_admission=True, scheduled_by_this_command=False,
                argv=["srun", "--exact", "--immediate=5", "--threads=1", "--chdir=/", "--jobid=" + PARENT,
                      "--nodes=1", "--ntasks=1", "--nodelist=" + NODE, "--gres=none", "--cpus-per-task=4",
                      "--mem=49152M", "--time=00:04:00", "--job-name=" + label_cpu, *payload])


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    for mode in ("stage", "start", "readback", "cpu-command", "compute-pre", "compute-gpu", "compute-post"):
        command = sub.add_parser(mode)
        command.add_argument("--request", required=True)
        command.add_argument("--manifest-sha", required=True)
        if mode == "start":
            for name in ("authority", "release"):
                command.add_argument("--" + name, type=Path, required=True)
                command.add_argument("--" + name + "-sha", required=True)
            command.add_argument("--stage-sha", required=True)
        if mode in {"readback", "cpu-command"}:
            command.add_argument("--outcome-sha", required=True)
        if mode == "cpu-command":
            command.add_argument("--cpu-request", required=True)
        if mode.startswith("compute-"):
            command.add_argument("--intent-sha", required=True)
    args = ap.parse_args()
    root = path_for(args.request)
    if args.mode == "stage":
        out = stage(args.request, args.manifest_sha)
    else:
        source(root, args.manifest_sha)
        old = ancestor(root, args.request)
        if args.mode == "start":
            out = start(root, old, args)
        elif args.mode.startswith("compute-"):
            compute(root, old, args)
            return
        else:
            out = independent(root, old, args)
            if args.mode == "cpu-command":
                out = reader_command(root, out, args)
    print(wire(out).decode(), end="", flush=True)


if __name__ == "__main__":
    main()
