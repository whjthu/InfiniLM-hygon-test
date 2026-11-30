"""One controlled n14 GPU attempt for the .6156-qualified B10 input."""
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
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import held_child
import owned_processes
import slurm_accounting
import snapshot


HERE = Path(__file__).resolve().parent
R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
RESULTS = R / "results"
NODE, PARENT, UID = "f13r1n14", "1103606", 154459
HOST = "/usr/local/python3.12/bin/python3"
APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
CPU_REQUEST = "aec09f48fe3749df858bef73518f84ea"
STAGE = RESULTS / ("hymotion-b10-pipe-cpu-" + CPU_REQUEST[:12] + "-" + CPU_REQUEST)
QUALIFIED = RESULTS / "training-hymotion-target-meta-CPU-v2/source"
DATA = RESULTS / "hymotion-dual-cache-native-307a9a4ecb01/evidence/train-cache"
RUNTIME = RESULTS / "training-t06-sdxl-runtime-v1"
WEIGHTS = R / "candidates/training-hymotion-official-base-v1"
CLIP = R / "candidates/training-hymotion-clip-text-only-32bd642-v1"
QWEN_ALIAS = Path("/public/home/aclsylqidf/shared/Qwen3-8B")
QWEN = QWEN_ALIAS.parent / ".infinifabric-models-20261027-fef304a05440/Qwen3-8B--b968826d9c46dd6066d109eabc6255188de91218"
HYHAL = Path("/usr/local/hyhal")
CPU_RESULT = "88ab63875976a3dd67105fd56dcd5656709001092b0c1884b7fa5db4ecb94894"
CPU_INDEPENDENT = "960d7ff29d76477e187e89b20e5a0416ed0f0acd8f38c5de6b1209efdea7e04b"
CPU_ROW = ["1103606.6156", "hymotion-b10-pipe-cpu-aec09f48fe37", "COMPLETED", "0:0",
           "20", NODE, "cpu=4,mem=20G,node=1", "2026-11-30T14:13:20", "2026-11-30T14:13:40"]
CPU_ARCHIVE = "838b9fb0d341928d2a19aca1f68e73ffd9640161ae5eb99b2546b1045f707801"
FRAME_MF = "50df5507dfe61dc7e1da3b1cba98a407e50920777e650f9b8b0493cb1a3b7797"
UPSTREAM_MF = "6b4d8a42486c7c4eb38a9addaa58bcf57377b735acf2fda2a704c85c65a1ef58"
WHEEL = "aa1db4bed13bd04952f28a53cdf4336d1ab60417c1d9698d7a239fec1cf2bcf8"
WORKER = "16e62376db64b283e95e8fa5af461486a59bfcc16e17795e24d3d359ca4d74f2"
SEALED = "4418e2bfd1594457ed61c5b4d17b6c5c80c7a252e3a16090bdd6d815148eb81c"
BACKEND = "99915023036852297754fe479fbd9374de26e6750398eec20327e815ee1f3112"
TRAIN_DATA = "bf1e602e709febf7e166f7052170144d7f96f4701dcbf7c76cab5f02f41d51cd"
COLUMNS = "JobIDRaw,JobName%100,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End"
STEP = re.compile(r"1103606\.[0-9]+")
UUID = re.compile("[0-9a-f]{32}")
HEX = re.compile("[0-9a-f]{64}")
PCI = re.compile(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")
SECONDS = 720
ROLES = ("pre", "gpu", "post")


def need(ok, error):
    if not ok:
        raise ValueError(error)


def wire(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def put(path, value, raw=False):
    data = value if raw else wire(value)
    with path.open("xb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    return sha256(data).hexdigest()


def read(path, want=None, limit=1 << 20, private=False, collect=True):
    stat_fields = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    before = path.lstat()
    need(path.is_absolute() and path.resolve(strict=True) == path and stat.S_ISREG(before.st_mode)
         and 0 < before.st_size <= limit and (not private or
         (before.st_uid == UID and stat.S_IMODE(before.st_mode) == 0o600)), "EXACT_CANONICAL_BOUND_INPUT")
    digest = sha256()
    data = bytearray()
    extent = 0
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb") as stream:
        opened = os.fstat(stream.fileno())
        for block in iter(lambda: stream.read(1 << 20), b""):
            extent += len(block)
            need(extent <= limit, "BOUNDED_INPUT_READ")
            digest.update(block)
            if collect:
                data.extend(block)
        after = os.fstat(stream.fileno())
    need(stat_fields(before) == stat_fields(opened) == stat_fields(after) == stat_fields(path.lstat())
         and extent == before.st_size and (want is None or digest.hexdigest() == want), "EXACT_INPUT_IDENTITY_AND_SHA")
    return (bytes(data) if collect else digest.hexdigest()), extent


def doc(path, want=None, private=False, limit=1 << 20):
    def pairs(fields):
        out = dict(fields)
        need(len(out) == len(fields), "EXACT_JSON_NONREPEATING_FIELDS")
        return out
    return json.loads(read(path, want, limit, private)[0], object_pairs_hook=pairs)


def verify_manifest(signature):
    members = doc(HERE / "SOURCE_FILES.json", signature)
    expected = {"owner.py", "guest_guard.py", "held_child.py", "owned_processes.py",
                "snapshot.py", "slurm_accounting.py", "ASSETS.json", "DEPENDENCIES.json"}
    need(set(members) == expected, "EXACT_HOST_OWNER_CLOSURE")
    for name, pin in members.items():
        _, count = read(HERE / name, pin["SHA256"], pin["bytes"])
        need(count == pin["bytes"], "EXACT_OWNER_MEMBER_EXTENT")


def originals():
    result = doc(STAGE / "result.json", CPU_RESULT, limit=32768)
    worker = result["worker"]
    need(result["request"] == worker["request"] == CPU_REQUEST and result["rc"] == 0 and
         worker["step"] == CPU_ROW[0] and worker["passed"] is True and worker["GPU"] == 0 and
         worker["projected_backend_SHA256"] == BACKEND and worker["exact_motion_state_keys"] == 422 and
         worker["conditioning_tensors"] == 4 and worker["native_cache_rows"] == 1 and worker["native_cache_frames"] == 128 and
         worker["native_state_dtypes"] == {"torch.bfloat16": 422} and worker["torchdiffeq_version"] == "0.2.5" and
         worker["optimizer_updates"] == worker["native_forwards"] == 0, "EXACT_ACTUAL_6156_ORIGINAL_PIPELINE")
    framework = doc(QUALIFIED / "FRAMEWORK_SUBSET.json", FRAME_MF)["files"]
    upstream = doc(QUALIFIED / "META_SPEC.json", UPSTREAM_MF)["upstream_files"]
    assets = doc(HERE / "ASSETS.json")
    deps = doc(HERE / "DEPENDENCIES.json")
    need(deps["wheel_SHA256"] == WHEEL and deps["version"] == "0.2.5" and len(deps["members"]) > 0,
         "EXACT_6156_PRIVATE_DEPENDENCY_WHEEL")
    read(STAGE / "bundle/worker.py", WORKER, 5883)
    read(STAGE / "bundle/sealed_pipeline.py", SEALED, 2642)
    for root, members in ((QUALIFIED / "framework", framework), (STAGE / "upstream", {**upstream, **assets}),
                          (STAGE / "python-dependencies", deps["members"])):
        for name, pin in members.items():
            _, size = read(root / name, pin["SHA256"], pin["bytes"])
            need(size == pin["bytes"], "EXACT_6156_REUSED_RELATIVE_MEMBER")
    read(DATA / "training-data-manifest.json", TRAIN_DATA, 575)
    read(WEIGHTS / "HY-Motion-1.0/config.yml", "ed90095c0d6a8032520ebdd14a2294adb43a19916dd84d4751e36dcecb5c6427", 956)
    need((WEIGHTS / "HY-Motion-1.0/latest.ckpt").stat().st_size == 4171703514 and
         QWEN_ALIAS.resolve(strict=True) == QWEN and Path("/opt/hyhal").resolve(strict=True) == HYHAL,
         "EXACT_PUBLISHER_EXTENT_AND_ORIGINAL_SHARED_ALIASES")
    read(QWEN / "config.json", "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30", 728)
    read(CLIP / "config.json", "8a09b467700c58138c29d53c605b34ebc69beaadd13274a8a2af8ad2c2f4032a", 4519)
    return len(framework), len(upstream), len(deps["members"])


def scope(request):
    need(UUID.fullmatch(request) and request != CPU_REQUEST, "EXACT_FRESH_B10_REQUEST")
    return RESULTS / ("hymotion-b10-first-update-" + request)


def label(request, role):
    return "hymotion-b10-first-update-" + request[:12] + "-" + role


def query(*argv):
    data = subprocess.check_output(argv, timeout=8, env=dict(os.environ, TZ="UTC", LC_ALL="C"))
    need(len(data) <= 4 << 20, "BOUNDED_AUTHORITATIVE_SLURM_REPLY")
    return data.decode().splitlines()


def fields(line, separator=" "):
    parts = [part.split("=", 1) for part in line.split(separator) if "=" in part]
    out = dict(parts)
    need(len(parts) == len(out), "EXACT_NONREPEATING_SCHEDULER_FIELDS")
    return out


def acct(*ids):
    rows = [line.split("|") for line in query("sacct", "-nP", "-j", ",".join(ids), "-S", "2026-11-30T00:00:00", "-o", COLUMNS)]
    need(all(len(row) == 9 for row in rows), "EXACT_NINE_UTC_ACCOUNTING_FIELDS")
    return rows


def utc(value):
    need(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", value), "EXACT_ORIGINAL_UTC_TIMESTAMP")
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp()


def closed(row, now):
    need(type(row) is list and len(row) == 9 and all(type(value) is str for value in row)
         and STEP.fullmatch(row[0]) and slurm_accounting.is_terminal(row)
         and row[4].isdigit() and utc(row[7]) <= utc(row[8]) <= now + 1
         and abs(utc(row[8]) - utc(row[7]) - int(row[4])) <= 1, "EXACT_BOUND_TERMINAL_ROW")
    return utc(row[8])


def resources(raw, role):
    conf = fields(raw, ",")
    mem = ("64000M", "62.50G") if role == "gpu" else ("4096M", "4G")
    return len(conf) == len(raw.split(",")) and conf in [
        dict(cpu="8", mem=m, node="1", **{"gres/dcu": "1"}) if role == "gpu" else dict(cpu="2", mem=m, node="1")
        for m in mem]


def membership(value):
    if re.fullmatch(r"f\d+r\d+n\d+", value):
        return {value}
    need(value not in ("", "Unknown", "(null)", "None assigned"), "EXACT_CURRENT_PLACEMENT")
    rows = query("scontrol", "show", "hostnames", value)
    need(rows and all(re.fullmatch(r"f\d+r\d+n\d+", n) for n in rows), "EXACT_ACTUAL_HOSTLIST")
    return set(rows)


def census(request, holder, deadline, admitted=()):
    rows = list(map(fields, query("scontrol", "show", "job", PARENT, "--oneliner")))
    queues = [q.split("|") for q in query("squeue", "-h", "-j", PARENT, "-o", "%i|%T|%N")]
    need(len(rows) == len(queues) == 1 and rows[0]["JobId"] == PARENT and queues[0][:2] == [PARENT, "RUNNING"]
         and rows[0]["JobState"] == "RUNNING" and rows[0]["UserId"].endswith(f"({UID})") and
         NODE in membership(rows[0]["NodeList"]) and NODE in membership(queues[0][2]) and
         utc(rows[0]["EndTime"]) >= deadline, "EXACT_PARENT_UID_NODE_BUDGET")
    for line in query("scontrol", "show", "step", PARENT, "--oneliner"):
        item = fields(line)
        handle = item["StepId"]
        if handle not in (PARENT + ".batch", PARENT + ".extern"):
            need(STEP.fullmatch(handle) and (NODE not in membership(item["NodeList"]) or
                 item["State"] in slurm_accounting.TERMINAL), "LIVE_NUMBERED_CONTROLLER_CONFLICT")
    for line in query("squeue", "--steps", "-h", "-j", PARENT, "-o", "%i|%N"):
        handle, placement = line.split("|")
        if handle not in (PARENT + ".batch", PARENT + ".extern"):
            need(STEP.fullmatch(handle) and NODE not in membership(placement), "LIVE_NUMBERED_QUEUE_CONFLICT")
    accounting = acct(PARENT)
    for required in (holder, CPU_ROW, *admitted):
        need([row for row in accounting if row[0] == required[0]] == [required], "EXACT_PREVIOUS_AND_CURRENT_ACCOUNTING")
    floor = int(holder[0].split(".")[1])
    for row in accounting:
        if STEP.fullmatch(row[0]) and int(row[0].split(".")[1]) > floor and NODE in membership(row[5]) and row not in admitted:
            need(not any(key.startswith("gres/") for key in fields(row[6], ",")), "LATER_GPU_REQUIRES_CURRENT_RELEASE")
            closed(row, time.time())
    for role in ROLES:
        need([row for row in accounting if row[1] == label(request, role)] ==
             [row for row in admitted if row[1] == label(request, role)], "EXACT_NO_ROLE_REPLAY")


def holder_release(value, request):
    row, pci, boot = value["holder"], value["pci"], value["boot"]
    need(value["request"] == request and value["parent"] == PARENT and value["node"] == NODE
         and value["worker_returned"] is value["independent_physical_clean"] is True and
         HEX.fullmatch(value["source_SHA256"]) and len(pci) == len(set(pci)) == 8 and pci == sorted(pci)
         and all(PCI.fullmatch(x) for x in pci) and re.fullmatch("[0-9a-f-]{36}", boot),
         "EXACT_ROOT_AUTHENTICATED_RELEASE_AND_PHYSICAL_IDENTITY")
    closed(row, time.time())
    need(row[5] == NODE and row[2:4] == ["COMPLETED", "0:0"] and
         fields(row[6], ",") == {"cpu": "8", "gres/dcu": "8", "mem": "16G", "node": "1"} and
         re.fullmatch(r"training80-dcu-standby-[0-9a-f]{12}-" + NODE, row[1]),
         "EXACT_RECENT_OWNED_EIGHT_DCU_HOLDER_ONLY")
    return row, pci, boot


@contextmanager
def lock():
    import fcntl
    path = RESULTS / ".training80-dcu-standby.lock"
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        a, b = os.fstat(fd), path.lstat()
        need(stat.S_ISREG(a.st_mode) and a.st_uid == UID and (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino),
             "EXACT_SHARED_STANDBY_FLOCK")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def grant_gate(value, request, release_pin, owner_pin, now):
    need(value["request"] == request and value["parent"] == PARENT and value["node"] == NODE and
         value["root_GO"] is value["ordinary_excluded"] is value["single_gpu_attempt"] is True and
         value["release_SHA256"] == release_pin and value["owner_manifest_SHA256"] == owner_pin and
         value["qualified_CPU_result_SHA256"] == CPU_RESULT and value["qualified_CPU_accounting_SHA256"] == CPU_INDEPENDENT
         and re.fullmatch("[0-9a-f]{40}", value["source_publication"]) and type(value["port"]) is int and
         20000 <= value["port"] <= 60999 and type(value["issued_epoch"]) in (float, int)
         and 0 <= now - value["issued_epoch"] <= 65 and value["valid_until"] >= now + SECONDS,
         "EXACT_FRESH_ONE_CARD_ROOT_GRANT")


def step_argv(request, role, owner_pin):
    gpu = role == "gpu"
    return ["srun", "--threads=1", "--exact", "--immediate=5", "--chdir=/", "--kill-on-bad-exit=1",
            "--jobid=" + PARENT, "-N1", "-n1", "--nodelist=" + NODE, "--cpus-per-task=" + ("8" if gpu else "2"),
            "--mem=" + ("64000M" if gpu else "4096M"), "--gres=" + ("dcu:1" if gpu else "none"),
            "--time=" + ("00:08:00" if gpu else "00:01:00"), "--job-name=" + label(request, role),
            HOST, "-I", "-S", "-B", str(HERE / "owner.py"), role,
            "--request", request, "--manifest-sha", owner_pin]


def guest_argv(work, scratch, grant_pin, pre_pin):
    parents = ((HERE, "/owner-code", "ro"), (work / "authority", "/authority", "ro"),
               (work / "durable", "/output", "rw"), (scratch, "/tmp", "rw"),
               (STAGE / "bundle", "/bundle", "ro"), (STAGE / "upstream", "/hymotion-src", "ro"),
               (STAGE / "python-dependencies", "/project-dependencies", "ro"),
               (QUALIFIED, "/qualified", "ro"), (DATA, "/data", "ro"), (WEIGHTS, "/weights", "ro"),
               (QWEN, "/qwen", "ro"), (CLIP, "/clip", "ro"), (RUNTIME, "/training-runtime", "ro"),
               (HYHAL, "/opt/hyhal", "ro"))
    argv = [APPTAINER, "exec", "--rocm", "--contain", "--no-mount", "home,cwd", "--pwd", "/"]
    for source, target, mode in parents:
        need(source.is_dir() and source.resolve(strict=True) == source, "EXACT_CANONICAL_DECLARED_CONTAINER_MOUNT")
        argv.extend(("--bind", f"{source}:{target}:{mode}"))
    shell = """set -euo pipefail
umask 077
ulimit -c 0
source /opt/dtk/env.sh >&2
unset PYTHONPYCACHEPREFIX MIOPEN_SYSTEM_DB_PATH MIOPEN_LOCKFILE_DIR MIOPEN_LOCKFILE_PATH
export HOME=/tmp XDG_CACHE_HOME=/tmp/.cache XDG_CONFIG_HOME=/tmp/.config TMPDIR=/tmp HF_HOME=/tmp/hf
export PYTHONPATH=/project-dependencies:/training-runtime/site PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
exec /usr/bin/python3 -B -u /owner-code/guest_guard.py "$1" "$2"
"""
    return [*argv, str(R / "containers/dtk26-sandbox-r1"), "/bin/bash", "--noprofile", "--norc",
            "-c", shell, "hymotion-b10", grant_pin, pre_pin]


def site(request, role):
    step = os.environ.get("SLURM_JOB_ID", "") + "." + os.environ.get("SLURM_STEP_ID", "")
    need(os.geteuid() == UID and socket.gethostname().split(".")[0] == NODE and STEP.fullmatch(step)
         and Path.cwd() == Path("/") and in_step(os.getpid(), step)
         and os.environ.get("SLURM_CPUS_PER_TASK") == ("8" if role == "gpu" else "2"),
         "EXACT_NUMBERED_UID_CGROUP_CWD_AND_CPU")
    selected = [fields(line) for line in query("scontrol", "show", "step", step, "--oneliner")]
    need(len(selected) == 1 and selected[0]["StepId"] == step and selected[0]["State"] == "RUNNING" and
         selected[0]["NodeList"] == NODE and selected[0].get("Name", selected[0].get("JobName")) == label(request, role)
         and resources(selected[0]["TRES"], role), "EXACT_RUNNING_NUMBERED_STEP_LABEL_AND_TRES")
    ids = os.environ.get("SLURM_STEP_GPUS", "")
    if role == "gpu":
        need(ids.isdecimal() and os.environ.get("SLURM_GPUS_ON_NODE") == "1", "EXACT_ASSIGNED_ONE_DCU_ENV")
    else:
        need(ids in ("", "(null)") and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0"),
             "EXACT_ZERO_GRES_ROLE_ENV")
    return step


def in_step(pid, step):
    needle = f"/job_{PARENT}/step_{step.split('.')[1]}/"
    return any(needle in line + "/" for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines())


def leftovers(step):
    found = []
    for pid, row in owned_processes.snapshot().items():
        try:
            if row["state"] not in ("Z", "X") and in_step(pid, step):
                found.append(pid)
        except (FileNotFoundError, ProcessLookupError):
            continue
    return sorted(found)


def physical(shape, step):
    snapshot.NODE = NODE
    actual = snapshot.snapshot(False)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", shape["port"]))
    need(actual["step"] == step and actual["boot_id"] == shape["boot"] and actual["pci"] == shape["pci"]
         and actual["kfd_holder_count"] == 0 and actual["full_fd_inventory_performed"] is True,
         "EXACT_CURRENT_BOOT_8PCI_FULL_FD_KFD_PORT")
    return dict(actual, request=shape["request"], port=shape["port"], port_clear=True)


def error_record(exc):
    message = str(exc)
    return dict(type=type(exc).__name__, code=message if re.fullmatch("[A-Z0-9_]{1,100}", message) else None,
                message_SHA256=sha256(message.encode("utf-8", errors="replace")).hexdigest())


def held_run(argv, log, timeout, ready=None):
    child, anchor, result, error, registry = None, {}, {}, None, {}
    previous = signal.getsignal(signal.SIGTERM)

    def stop(*_):
        raise TimeoutError("OWNED_WRAPPER_STOP")

    signal.signal(signal.SIGTERM, stop)
    try:
        with log.open("xb") as out:
            child = subprocess.Popen(argv, cwd="/", stdin=subprocess.DEVNULL, stdout=out,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            anchor = dict(PID=child.pid, PGID=child.pid, start_new_session=True)
            if ready:
                ready(child.pid, registry)
            child.wait(timeout=timeout)
    except BaseException as exc:
        error = error_record(exc)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            result = held_child.cleanup_held(child, anchor, time.time() + 12)
        except BaseException as exc:
            error = {"prior": error, "cleanup": error_record(exc)}
        finally:
            signal.signal(signal.SIGTERM, previous)
    return dict(invoked=child is not None, returncode=child.returncode if child else None,
                held=result, error=error, owner_registry=registry)


def compute(args):
    role = args.mode
    work = scope(args.request)
    authority = work / "authority"
    operation = doc(authority / (role + "-intent.json"), private=True)
    pin = operation["authority_SHA256"]
    shape = doc(authority / "grant.json", pin, private=True)
    step = site(args.request, role)
    need(shape["request"] == operation["request"] == args.request and operation["role"] == role and
         shape["owner_manifest_SHA256"] == args.manifest_sha and shape["epoch"] <= time.time() < shape["deadline"],
         "EXACT_ACTIVE_ROLE_AUTHORITY")
    actual = physical(shape, step)
    if role == "pre":
        need(not leftovers(shape["holder"][0]), "EXACT_PRIOR_HOLDER_NO_LIVE_SCOPE_PIDS")
        return put(authority / "pre.json", actual)
    pre_pin = operation["pre_SHA256"]
    pre = doc(authority / "pre.json", pre_pin, private=True)
    if role == "post":
        gpu = doc(authority / "gpu-terminal.json", operation["GPU_terminal_SHA256"], private=True)
        closed(gpu, time.time())
        need(gpu[5] == NODE and resources(gpu[6], "gpu") and gpu[1] == label(args.request, "gpu") and
             acct(gpu[0]) == [gpu] and not leftovers(gpu[0]) and
             actual["monotonic_ns"] > pre["monotonic_ns"], "EXACT_INDEPENDENT_GPU_TERMINAL_PROCESS_CLEARANCE")
        actual["terminal_gpu"] = gpu[0]
        final = work / "gpu-child.json"
        actual["wrapper_observed"] = final.is_file()
        if final.is_file():
            child = doc(final, private=True)
            current = owned_processes.snapshot()
            need(child["step"] == gpu[0] and child["request"] == args.request and not any(
                int(pid) in current and current[int(pid)]["state"] not in ("Z", "X") and
                current[int(pid)]["startticks"] == saved["startticks"] for pid, saved in child["owner_registry"].items()),
                 "EXACT_POST_CHECKED_TRACKED_CHILD_IDENTITIES")
        return put(authority / "post.json", actual)
    need(0 <= actual["monotonic_ns"] - pre["monotonic_ns"] <= 65_000_000_000 and pre["step"] != step,
         "EXACT_FRESH_SAME_NODE_ZERO_GRES_PRE")
    info = [line.split(" - ", 1) for line in Path("/proc/self/mountinfo").read_text().splitlines()]
    local = [(parts[0].split()[4], parts[1].split()[0]) for parts in info if len(parts) == 2
             and parts[0].split()[4] in ("/", "/tmp")]
    need(local, "EXACT_EFFECTIVE_NODE_TMP_MOUNT")
    longest = max(len(path) for path, _ in local)
    active = [fstype for path, fstype in local if len(path) == longest]
    need(len(active) == 1 and active[0] in ("ext4", "xfs", "tmpfs"), "EXACT_NODE_LOCAL_SCRATCH_FS")
    scratch = Path(tempfile.mkdtemp(prefix="hmb10-", dir="/tmp"))
    need(scratch.resolve(strict=True) == scratch and stat.S_IMODE(scratch.stat().st_mode) == 0o700,
         "EXACT_PRIVATE_NODE_TMP")
    put(scratch / ".owner.json", dict(request=args.request, step=step))
    put(work / "gpu-start.json", dict(request=args.request, step=step, assigned=os.environ["SLURM_STEP_GPUS"],
                                     PCI=actual["pci"], scratch_retained=True))

    def owned(pid, registry):
        found = owned_processes.snapshot()[pid]
        need(found["PPID"] == os.getpid() and found["PGID"] == pid and in_step(pid, step), "EXACT_NATIVE_CHILD_CUSTODY")
        registry[pid] = {name: found[name] for name in ("PID", "PPID", "PGID", "startticks")}

    argv = guest_argv(work, scratch, pin, pre_pin)
    outcome = held_run(argv, work / "native.log", min(440, shape["deadline"] - time.time() - 45), owned)
    put(work / "gpu-child.json", dict(outcome, request=args.request, step=step))
    need(outcome["returncode"] == 0 and outcome["error"] is None and outcome["held"].get("reaped") is True,
         "EXACT_NATIVE_CHILD_SUCCESS_AND_REAPED")
    return outcome


def role_row(request, role, deadline):
    def select():
        got = [row for row in acct(PARENT) if row[1] == label(request, role)]
        need(len(got) <= 1 and (not got or got[0][5] == NODE and resources(got[0][6], role)), "EXACT_ONCE_PHASE_TRES")
        return got[0] if got else None
    found = slurm_accounting.wait_terminal(select, time.monotonic() + max(0, min(18, deadline-time.time())),
                                            interval=1, max_observations=12)
    row = found["row"]
    if row is not None:
        closed(row, time.time())
    return row, found


def science(work, row):
    log = work / "native.log"
    raw, _ = read(log, limit=16 << 20, private=True)
    candidates = []
    for line in raw.decode(errors="replace").splitlines():
        if line.startswith("{") and '"native_flow_matching_first_update"' in line:
            value = json.loads(line)
            if type(value) is dict and value.get("case") == "native_flow_matching_first_update":
                candidates.append(value)
    need(len(candidates) == 1, "EXACT_SINGLE_NATIVE_B10_RESULT_MARKER")
    result = candidates[0]
    need(result["step"] == row[0] and result["sample"] == "accad-female1-b10-128" and
         result["case"] == "native_flow_matching_first_update" and result["frames"] == 128 and result["dimensions"] == 201
         and result["backend_projection_SHA256"] == BACKEND and result["training_data_manifest_SHA256"] == TRAIN_DATA
         and result["completed_optimizer_updates"] == 1 and result["learning_rate"] == 1e-4
         and math.isfinite(result["loss"]) and 0 < result["grad_norm"] < math.inf
         and HEX.fullmatch(result["adapter_before"]) and HEX.fullmatch(result["adapter_after"])
         and result["adapter_before"] != result["adapter_after"] and
         result["formal_case_qualified"] is result["domain_effect_qualified"] is False,
         "EXACT_REAL_FINITE_POSITIVE_LR_B10_FIRST_UPDATE")
    guard = doc(work / "durable/device.json", private=True)
    need(guard["step"] == row[0] and guard["visible_device_count"] == 1 and
         guard["assigned_PCI"] in guard["physical_PCI"] and len(guard["physical_PCI"]) == 8,
         "EXACT_NATIVE_ONE_DEVICE_WITNESS")
    output = work / "durable/train"
    journal = doc(output / "steps.ndjson", limit=8192)
    need(journal["global_step"] == 1 and journal["sample_id"] == result["sample"] and
         journal["loss"] == result["loss"] and journal["grad_norm"] == result["grad_norm"],
         "EXACT_NATIVE_STEP_LEDGER_AND_RESULT")
    artifacts = result["artifact_file_SHA256"]
    need(set(artifacts) == {"checkpoint-1/state.pt", "adapter-final.safetensors"}, "EXACT_NATIVE_OUTPUT_MEMBER_SET")
    for name, pin in artifacts.items():
        read(output / name, pin, 512 << 20, collect=False)
    return result


def launch(args):
    need(os.geteuid() == UID and "SLURM_STEP_ID" not in os.environ, "EXACT_PROJECT_HOST_OWNER")
    request = args.request
    work = scope(request)
    authority = work / "authority"
    release = doc(args.release, args.release_sha, private=True)
    holder, pci, boot = holder_release(release, request)
    grant = doc(args.grant, args.grant_sha, private=True)
    grant_gate(grant, request, args.release_sha, args.manifest_sha, time.time())
    originals()
    rows, roles, errors = {}, {}, []
    attempted, post_clear, result = False, False, None
    with lock():
        epoch = time.time()
        deadline = epoch + SECONDS
        census(request, holder, deadline)
        grant_gate(grant, request, args.release_sha, args.manifest_sha, time.time())
        work.mkdir(mode=0o700)
        authority.mkdir(mode=0o700)
        (work / "durable").mkdir(mode=0o700)
        binding = dict(request=request, holder=holder, boot=boot, pci=pci, port=grant["port"],
                       epoch=epoch, deadline=deadline, owner_manifest_SHA256=args.manifest_sha,
                       release_SHA256=args.release_sha, CPU_result_SHA256=CPU_RESULT)
        auth_pin = put(authority / "grant.json", binding)
        put(authority / "release.json", read(args.release, args.release_sha, private=True)[0], raw=True)

        def phase(role, **extra):
            put(authority / (role+"-intent.json"), dict(request=request, role=role, authority_SHA256=auth_pin, **extra))
            roles[role] = held_run(step_argv(request, role, args.manifest_sha), work / (role + ".log"),
                                  min(490 if role == "gpu" else 65, deadline-time.time()-8))
            row, detail = role_row(request, role, deadline)
            put(work / (role + "-accounting.json"), detail)
            rows[role] = row
            return row

        try:
            pre = phase("pre")
            need(pre is not None and pre[2:4] == ["COMPLETED", "0:0"] and roles["pre"]["returncode"] == 0 and
                 roles["pre"]["held"].get("reaped") is True, "EXACT_SUCCESSFUL_NEW_ZERO_GRES_PRE")
            pre_raw, _ = read(authority / "pre.json", private=True)
            pre_doc = json.loads(pre_raw)
            need(pre_doc["step"] == pre[0] and pre_doc["boot_id"] == boot and pre_doc["pci"] == pci and
                 pre_doc["kfd_holder_count"] == 0 and pre_doc["full_fd_inventory_performed"] is True and
                 pre_doc["port_clear"] is True, "EXACT_HOST_BOUND_ZERO_GRES_PRE")
            pre_pin = sha256(pre_raw).hexdigest()
            census(request, holder, deadline, [pre])
            grant_gate(grant, request, args.release_sha, args.manifest_sha, time.time())
            attempted = True
            phase("gpu", pre_SHA256=pre_pin)
        except BaseException as exc:
            errors.append(error_record(exc))
        if attempted:
            try:
                if rows.get("gpu") is None:
                    rows["gpu"], _ = role_row(request, "gpu", deadline)
                gpu = rows["gpu"]
                need(gpu is not None, "EXACT_GPU_TERMINAL_UNKNOWN_KEEP_SEALED")
                gpu_terminal_sha = put(authority / "gpu-terminal.json", gpu)
                post = phase("post", pre_SHA256=pre_pin, GPU_terminal_SHA256=gpu_terminal_sha)
                need(post is not None and post[2:4] == ["COMPLETED", "0:0"] and roles["post"]["returncode"] == 0 and
                     roles["post"]["held"].get("reaped") is True and utc(gpu[8]) <= utc(post[7]),
                     "EXACT_INDEPENDENT_ZERO_GRES_POST")
                after = doc(authority / "post.json", private=True)
                need(after["terminal_gpu"] == gpu[0] and after["step"] == post[0] and after["boot_id"] == boot and
                     after["pci"] == pci and after["kfd_holder_count"] == 0 and after["full_fd_inventory_performed"] is True and
                     after["port_clear"] is True, "EXACT_POST_SAME_BOOT_PCI_AND_CLEAN_DEVICES")
                post_clear = True
            except BaseException as exc:
                errors.append(error_record(exc))
        put(work / "dispatch-terminal.json", dict(request=request, rows=rows, roles=roles, errors=errors,
                                                   GPU_attempted=attempted, post_clean=post_clear))
    if rows.get("gpu") is not None and rows["gpu"][2:4] == ["COMPLETED", "0:0"]:
        try:
            need(roles["gpu"]["returncode"] == 0 and roles["gpu"]["held"].get("reaped") is True,
                 "EXACT_ORIGINAL_GPU_WRAPPER_RETURN")
            result = science(work, rows["gpu"])
        except BaseException as exc:
            errors.append(error_record(exc))
    outcome = dict(request=request, passed=bool(result and post_clear and not errors), errors=errors,
                   planned_updates=1, planned_forwards=1, rows=rows, GPU_attempted=attempted,
                   post_clean=post_clear, worker=result, independent_readback_required=True,
                   formal_case_qualified=False, domain_effect_qualified=False)
    put(work / "outcome.json", outcome)
    return outcome


def observe(request):
    work = scope(request)
    value = doc(work / "outcome.json", private=True)
    dispatch = doc(work / "dispatch-terminal.json", private=True)
    need(value["request"] == dispatch["request"] == request and value["rows"] == dispatch["rows"] and
         value["GPU_attempted"] == dispatch["GPU_attempted"] and value["post_clean"] == dispatch["post_clean"],
         "EXACT_INDEPENDENT_DISPATCH_AND_OUTCOME_JOIN")
    rows = [row for row in value["rows"].values() if row is not None]
    actual = acct(CPU_ROW[0], *(row[0] for row in rows))
    need(sorted(actual) == sorted([CPU_ROW, *rows]), "EXACT_INDEPENDENT_NUMBERED_ACCOUNTING_WITH_ORIGINAL_6156")
    if value["post_clean"]:
        roles = value["rows"]
        pre = doc(work / "authority/pre.json", private=True)
        post = doc(work / "authority/post.json", private=True)
        need(pre["step"] == roles["pre"][0] and post["step"] == roles["post"][0] and
             post["terminal_gpu"] == roles["gpu"][0] and post["boot_id"] == pre["boot_id"] and post["pci"] == pre["pci"]
             and post["kfd_holder_count"] == 0 and post["full_fd_inventory_performed"] is True and post["port_clear"] is True,
             "EXACT_INDEPENDENT_TERMINAL_PHYSICAL_READBACK")
    if value["worker"] is not None:
        need(science(work, value["rows"]["gpu"]) == value["worker"], "EXACT_INDEPENDENT_CHECKPOINT_AND_ADAPTER_REHASH")
    return dict(request=request, exact_accounting=value["rows"], post_clean=value["post_clean"],
                attempted_GPU=value["GPU_attempted"], scientific_passed=value["passed"],
                planned_updates=1, actual_updates=None if value["worker"] is None else 1,
                bad_or_unknown_GPU=value["GPU_attempted"] and value["rows"].get("gpu") is None)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    parser = arg.add_subparsers(dest="mode", required=True)
    for name in ("verify-assets", "start", "readback", *ROLES):
        mode = parser.add_parser(name)
        mode.add_argument("--manifest-sha", required=True)
        if name != "verify-assets":
            mode.add_argument("--request", required=True)
        if name == "start":
            for item in ("grant","release"):
                mode.add_argument("--"+item, type=Path, required=True)
                mode.add_argument("--"+item+"-sha", required=True)
    args = arg.parse_args()
    os.umask(0o077)
    verify_manifest(args.manifest_sha)
    if args.mode == "verify-assets":
        print(json.dumps(dict(actual_6156=CPU_ROW[0], members_originals=originals(), GPU_GO=False), sort_keys=True))
        return 0
    if args.mode in ROLES:
        compute(args)
        return 0
    value = launch(args) if args.mode == "start" else observe(args.request)
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)
    return 0 if args.mode == "readback" or value["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
