"""Read original RSS-v2 against a bounded cohort of own child exit controls."""
import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import select
import socket
import stat
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
PIN = "464e53ef2d3efbd2610f049758270f79db46f7380956bd2ccfa3d5b3cc16fb49"
PRIOR = "fc51ca4fd30db1af41fbf365f29844b83e83a5d44eb2f3afd2d7eaf5dcf7caf1"
BASE_RSS = R / "incoming/gemma-resume21-keeper-v2-8e44410c8bd443aeb1a6062dd0607cb7/base/rss_monitor.py"
STATM_FIELDS = ("size", "resident", "shared", "text", "lib", "data", "dt")
PID_STATE = frozenset("RSDZXTtKWPI")
MAX_ROWS = 7


def need(ok, code):
    if not ok:
        raise ValueError(code)


def sha(raw):
    return sha256(raw).hexdigest()


def source(path, pin, cap=128 << 10):
    before = path.lstat()
    need(path.is_absolute() and path.resolve(strict=True) == path and stat.S_ISREG(before.st_mode)
         and 0 < before.st_size <= cap, "EXACT_CANONICAL_PINNED_SOURCE")
    key = lambda x: (x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as stream:
        start = os.fstat(stream.fileno())
        raw = stream.read(cap + 1)
        end = os.fstat(stream.fileno())
    need(key(start) == key(end) == key(before) == key(path.lstat()) and len(raw) == before.st_size and sha(raw) == pin,
         "EXACT_STABLE_SOURCE_PIN")
    return raw


def rss_module(path):
    raw = source(path, PIN)
    spec = importlib.util.spec_from_file_location("exact_original_rss_v2", path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def parse_stat(raw):
    parts = raw.decode("ascii").rsplit(") ", 1)
    need(len(parts) == 2, "EXACT_PROC_STAT_FIELDS")
    fields = parts[1].split()
    need(len(fields) >= 20, "EXACT_PROC_STAT_FIELDS")
    pid = int(parts[0].split(" ", 1)[0])
    parent, flags, start = (int(fields[index]) for index in (1, 6, 19))
    need(len(parts) == 2 and fields[0] in PID_STATE and 0 < pid < 2**32 and 0 <= parent < 2**32
         and 0 <= flags < 2**64 and 0 < start < 2**63, "EXACT_PROC_STAT_FIELDS")
    return dict(PID=pid, PPID=parent, flags=flags, state=fields[0], startticks=start)


def parse_statm(raw):
    lines = raw.splitlines()
    cols = lines[0].split() if len(lines) == 1 else []
    need(len(cols) == 7 and all(col.isdigit() and len(col) <= 18 for col in cols), "EXACT_SEVEN_STATM_SCALARS")
    values = dict(zip(STATM_FIELDS, map(int, cols), strict=True))
    return dict(status="OBSERVED", pages=values, bytes=len(raw), SHA256=sha(raw))


def read_dirfd(fd, name, limit):
    need(name in ("stat", "status", "statm"), "BOUNDED_OWNED_PROC_LEAF")
    desc = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
    with os.fdopen(desc, "rb") as file:
        raw = file.read(limit + 1)
    need(0 < len(raw) <= limit, "BOUNDED_PROC_RECORD")
    return raw


def state(fd):
    return parse_stat(read_dirfd(fd, "stat", 8192))


def statm(fd):
    try:
        return parse_statm(read_dirfd(fd, "statm", 4096))
    except (OSError, ValueError) as error:
        return dict(status=type(error).__name__, errno=getattr(error, "errno", None), pages=None)


def valid_identity(observed, expected):
    return observed["PID"] == expected["PID"] and observed["startticks"] == expected["startticks"]


def observation_pair(rss, directory, expected, release=None, ready=None):
    before = state(directory)
    need(valid_identity(before, expected), "SAME_HELD_PID_AND_STARTTICKS")
    record = dict(stat_before=before, statm_before=statm(directory), raw_values_exported=False,
                  status_bracket_entered=False)

    def read_status():
        record["status_bracket_entered"] = True
        if release:
            release()
        if ready:
            record["terminal_barrier"] = ready()
        status = read_dirfd(directory, "status", 65536)
        record["statm_at_status"] = statm(directory)
        return status

    def read_after():
        after = state(directory)
        record["stat_after"] = after
        record["statm_after"] = statm(directory)
        return after

    try:
        record["rss_original_classifier"] = rss.checked_owned_rss(expected, before, read_status, read_after)
    except (OSError, ValueError) as error:
        record["pair_incomplete"] = dict(type=type(error).__name__, errno=getattr(error, "errno", None))
    record["same_dirfd"] = True
    return record


CHILD = """import os,select,sys
kind=sys.argv[1]; code=int(sys.argv[2])
if kind=='resident':
    body=bytearray(4*1024*1024)
    for i in range(0,len(body),4096):
        body[i]=93
os.write(1,b'READY!')
if select.select([0],[],[],3.0)[0] and os.read(0,1)==b'G':
    os._exit(code)
os._exit(125)
"""


def make_pidfd(pid):
    method = getattr(os, "pidfd_open", None)
    if method is None:
        return None, dict(status="API_ABSENT")
    try:
        result = method(pid, 0)
        info = select.poll()
        info.register(result, select.POLLIN | select.POLLHUP | select.POLLERR)
        return result, dict(status="OPENED", poll=info)
    except OSError as error:
        return None, dict(status="OS_REFUSED", errno=error.errno)


def observe_ready(pidfd, directory, deadline):
    if pidfd is not None:
        poller = select.poll()
        poller.register(pidfd, select.POLLIN | select.POLLHUP | select.POLLERR)
        timeout = max(0, int(min(.5, deadline-time.monotonic())*1000))
        observed = poller.poll(timeout)
        return dict(source="PIDFD_POLL", ready=bool(observed and any(mask & select.POLLIN for _, mask in observed)),
                    events=[mask for _, mask in observed])
    while time.monotonic() < deadline:
        try:
            if state(directory)["state"] in {"Z", "X"}:
                return dict(source="SAME_DIRFD_STAT", ready=True)
        except FileNotFoundError:
            return dict(source="SAME_DIRFD_STAT", ready=None)
        time.sleep(.001)
    return dict(source="SAME_DIRFD_STAT", ready=False)


def run_child(rss, kind, code, deadline):
    child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", CHILD, kind, str(code)],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    directory, pidfd, released = None, None, False
    result = dict(kind=kind, expected_exit=code, wait_completed=False, own_child=True)

    def remaining():
        left = min(3.5, deadline-time.monotonic())
        need(left > 0, "OWNED_EXIT_PROBE_DEADLINE")
        return left

    def release():
        nonlocal released
        need(not released, "RELEASE_CONTROLLED_CHILD_ONCE")
        child.stdin.write(b"G")
        child.stdin.flush()
        child.stdin.close()
        released = True

    try:
        active, _, _ = select.select([child.stdout], [], [], remaining())
        need(active and os.read(child.stdout.fileno(), 6) == b"READY!", "EXACT_OWNED_CHILD_HANDSHAKE")
        directory = os.open(f"/proc/{child.pid}", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        initial = state(directory)
        need(os.fstat(directory).st_uid == os.geteuid() and initial["PID"] == child.pid
             and initial["PPID"] == os.getpid() and initial["state"] not in {"Z", "X"}, "SAME_UNREAPED_OWNED_CHILD")
        result["initial_stat"] = initial
        saved = dict(PID=child.pid, startticks=initial["startticks"])
        pidfd, support = make_pidfd(child.pid)
        poller = support.pop("poll", None)
        result["pidfd"] = support
        if poller is not None:
            result["pidfd_before_release_events"] = [value for _, value in poller.poll(0)]
        result["live_original_read_owned_rss"] = rss.read_owned_rss(saved)
        if kind == "resident":
            result["held_same_fd_sample"] = observation_pair(rss, directory, saved)
            release()
        elif kind in {"normal_exit", "nonzero_exit"}:
            result["held_same_fd_sample"] = observation_pair(
                rss, directory, saved, release, lambda: observe_ready(pidfd, directory, time.monotonic()+.5))
        else:
            # The exact same bracket but with no scheduled delay lets status race actual exit.
            result["held_same_fd_sample"] = observation_pair(rss, directory, saved, release)
        if not released:
            release()
        result["before_wait_terminal_evidence"] = observe_ready(pidfd, directory, time.monotonic()+.5)
        result["just_before_wait_stat"] = state(directory)
        result["just_before_wait_statm"] = statm(directory)
        result["before_wait_original_read_owned_rss"] = rss.read_owned_rss(saved)
    except (OSError, ValueError) as error:
        result["observation_incomplete"] = dict(type=type(error).__name__, errno=getattr(error, "errno", None),
                                               code=str(error) if re.fullmatch("[A-Z0-9_]+", str(error)) else None)
    finally:
        # Closing the private pipe is sufficient. The child also has an internal finite timeout.
        if not child.stdin.closed:
            child.stdin.close()
        if child.stdout is not None:
            child.stdout.close()
        try:
            result["wait_returncode"] = child.wait(timeout=max(.1, min(3.5, deadline-time.monotonic())))
            result["wait_completed"] = True
        except subprocess.TimeoutExpired:
            result["wait_returncode"] = None
        if pidfd is not None:
            poll = select.poll()
            poll.register(pidfd, select.POLLIN | select.POLLHUP | select.POLLERR)
            result["pidfd_after_wait_events"] = [mask for _, mask in poll.poll(0)]
            os.close(pidfd)
        if directory is not None:
            os.close(directory)
    return result


def target_env(args):
    masks = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    number = os.environ.get("SLURM_STEP_ID", "")
    need(sys.platform == "linux" and os.geteuid() == 154459 and args.parent == "1103606"
         and os.environ.get("SLURM_JOB_ID") == args.parent and re.fullmatch(r"\d+", number)
         and args.node == socket.gethostname().split(".")[0] == "f13r1n12"
         and all(os.environ.get(key) == "-1" for key in masks)
         and os.environ.get("SLURM_STEP_GPUS") in (None, "", "0", "(null)")
         and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0", "(null)")
         and not re.search(r"gpu|dcu", os.environ.get("SLURM_TRES_PER_TASK", ""), re.I)
         and re.fullmatch("[0-9a-f]{32}", args.request) and number != "5372"
         and 1 <= args.races <= 4 and 10 <= args.budget <= 35, "ACTUAL_NEW_ZERO_GRES_OWNED_SHORT_CPU")
    pattern = rf"/job_{args.parent}(?:\.scope)?/step_{number}(?:\.scope)?(?:/|$|\n)"
    need(re.search(pattern, Path("/proc/self/cgroup").read_text()), "EXACT_ACTUAL_NUMBERED_CPU_CGROUP")
    return args.parent + "." + number


def fd_guard():
    for fd in Path("/proc/self/fd").iterdir():
        try:
            target = os.readlink(fd)
        except FileNotFoundError:
            continue
        need(target != "/dev/kfd" and not target.startswith("/dev/dri/"), "NO_GPU_FD_IN_ACTUAL_DIAGNOSTIC")


def inspect_cases(cases):
    live = cases[0].get("held_same_fd_sample", {}).get("rss_original_classifier", {})
    res = cases[0].get("held_same_fd_sample", {}).get("statm_at_status", {})
    resident_control = live.get("classification") == "MEASURED" and (res.get("pages") or {}).get("resident", 0) > 0
    clean_exit = all(item["wait_completed"] is True and item["wait_returncode"] == item["expected_exit"] for item in cases)
    deterministic = all(item.get("held_same_fd_sample", {}).get("terminal_barrier", {}).get("ready") is True
                        and item.get("held_same_fd_sample", {}).get("rss_original_classifier", {}).get("classification")
                        == "EXITED_DURING_SAMPLE" for item in cases[1:3])
    missing, incomplete, measured = [], [], []
    for ix, case in enumerate(cases):
        pair = case.get("held_same_fd_sample", {})
        quality = pair.get("rss_original_classifier", {}).get("classification")
        if quality == "LIVE_MISSING_RSS":
            missing.append(ix)
        if quality == "MEASURED":
            measured.append(ix)
        if not quality or "observation_incomplete" in case or any(
                pair[field]["status"] != "OBSERVED" for field in ("statm_before", "statm_at_status", "statm_after")
                if field in pair):
            incomplete.append(ix)
    return dict(resident_control_passed=resident_control, exit_controls_waited_expected=clean_exit,
                deterministic_exit_in_stat_status_bracket=deterministic,
                live_missing_rows=missing, incomplete_rows=incomplete, measured_rows=measured,
                strict_monitor_policy_changed=False, unknown_imputed_as_zero=False)


def write(path, value):
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    need(len(raw) <= 128 << 10, "BOUNDED_CPU_RESULT")
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return sha(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("request", "parent", "node", "manifest-sha"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--rss-source", type=Path, default=BASE_RSS)
    p.add_argument("--races", type=int, default=4)
    p.add_argument("--budget", type=int, default=30)
    args = p.parse_args()
    try:
        step = target_env(args)
        package = json.loads(source(HERE / "SOURCE_FILES.json", args.manifest_sha))
        need(set(package) == {"probe.py", "HANDOFF.md", "test_local.py"}, "EXACT_PROBE_MEMBER_SET")
        for name, item in package.items():
            need(len(source(HERE / name, item["SHA256"])) == item["bytes"], "EXACT_PROBE_MEMBER_EXTENT")
        rss = rss_module(args.rss_source)
        output = R / "results" / ("gemma-5372-rss-exit-cause-" + args.request)
        output.mkdir(mode=0o700)
        fd_guard()
        end = time.monotonic() + float(args.budget)
        want = [("resident", 0), ("normal_exit", 0), ("nonzero_exit", 7)] + [("immediate_race", 0)] * args.races
        cases = []
        for kind, code in want:
            if time.monotonic() >= end:
                break
            cases.append(run_child(rss, kind, code, end))
            if not cases[-1]["wait_completed"]:
                break
        fd_guard()
        check = inspect_cases(cases) if len(cases) >= 3 else dict(
            resident_control_passed=False, exit_controls_waited_expected=False,
            deterministic_exit_in_stat_status_bracket=False)
        result = dict(request=args.request, step=step, prior_step="1103606.5372", prior_projection_SHA256=PRIOR,
                      prior_peak_lower_bound_bytes=186406359040, original_rss_reader_SHA256=PIN,
                      planned_children=len(want), completed_observed_children=len(cases), cases=cases,
                      checks=check, GPU=0, model_loads=0, weight_opens=0, signals_sent=0, observed_page_size=os.sysconf("SC_PAGE_SIZE"),
                      clears_original_rss_coverage=False, same_live_missing_class_observed=bool(check.get("live_missing_rows")))
        result["passed"] = (len(cases) == len(want) and check["resident_control_passed"]
                            and check["exit_controls_waited_expected"] and check["deterministic_exit_in_stat_status_bracket"])
        stamp = write(output / "result.json", result)
        print(json.dumps(dict(step=step, passed=result["passed"], request=args.request, result_SHA256=stamp,
                              same_live_missing_reproduced=result["same_live_missing_class_observed"], GPU=0), sort_keys=True))
        return 0 if result["passed"] else 2
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(json.dumps(dict(passed=False, type=type(error).__name__, errno=getattr(error, "errno", None),
                              detail_SHA256=sha(str(error).encode()), GPU=0, signals_sent=0), sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
