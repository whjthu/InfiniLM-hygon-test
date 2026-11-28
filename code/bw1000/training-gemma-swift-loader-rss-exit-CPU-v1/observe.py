"""Observe one real frozen Swift loader with the production RSS-v2 sampling rule."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import stat
import subprocess
import sys
import time

import held_child
import identity_probe as ident
import owned_processes as owned
import rss_monitor as rss

HERE = Path(__file__).resolve().parent
R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
COLD_SHA = "2f523de3e6f927265741cbfe902376af288eb0d00b5ca023ae0041c9e983a51c"
PRIOR_COLD_RESULT = "269c727018cd533fe2b0a419ae756a7a427bae37c0d65fb718d5f1c259ea1685"
INTERVAL = .25
BOOTSTRAP = "import sys,os; assert sys.stdin.buffer.readline(4)==b'GO\\n'; os.execv(sys.executable,[sys.executable]+sys.argv[1:])"
TERMINAL = {"Z", "X", "x"}
DENY_PREVIOUS = {"063abb819eab4803a4accd3821a2b726", "8e44410c8bd443aeb1a6062dd0607cb7",
                 "beee3228972146a0a68d2fc4f23fcaa1"}
SOURCES = {"observe.py", "rss_monitor.py", "owned_processes.py", "held_child.py", "identity_probe.py",
           "cold/SOURCE_FILES.json", "cold/HANDOFF.md", "cold/MODEL_PROCESSOR_FILES.json", "cold/private_cache.py",
           "cold/probe.py", "cold/r31_modelscope_cache.py", "cold/render_worker.py", "cold/test_local.py"}


def need(ok, code):
    if not ok:
        raise ValueError(code)


def write(path, value):
    raw = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(raw).hexdigest()


def pin_sources(pin):
    raw = ident.source(HERE / "BUNDLE.json", pin)
    members = json.loads(raw)
    need(set(members) == SOURCES, "EXACT_RSS_SWIFT_SOURCE_CLOSURE")
    for name, value in members.items():
        body = ident.source(HERE / name, value["SHA256"])
        need(len(body) == value["bytes"], "EXACT_SOURCE_MEMBER_EXTENT")
    need(members["cold/SOURCE_FILES.json"]["SHA256"] == COLD_SHA
         and members["rss_monitor.py"]["SHA256"] == ident.PIN, "EXACT_FROZEN_LOADER_AND_RSS_V2")


def fd_guard():
    for entry in Path("/proc/self/fd").iterdir():
        try:
            target = os.readlink(entry)
        except FileNotFoundError:
            continue
        need(target != "/dev/kfd" and not target.startswith("/dev/dri/"), "NO_ACTUAL_GPU_DEVICE_FD")


def admission(args):
    step = os.environ.get("SLURM_STEP_ID", "")
    need(sys.platform == "linux" and os.geteuid() == 154459 and sys.dont_write_bytecode
         and socket.gethostname().split(".")[0] == args.node and args.node == "f13r1n12"
         and os.environ.get("SLURM_JOB_ID") == args.parent == "1103606" and step.isdecimal()
         and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
         and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "(null)", "0")
         and os.environ.get("SLURM_CPUS_PER_TASK") == "4" and len(os.sched_getaffinity(0)) >= 4
         and all(os.environ.get(key) == "-1" for key in
                 ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
         and any(f"/job_{args.parent}/step_{step}/" in row + "/"
                 for row in Path("/proc/self/cgroup").read_text().splitlines())
         and re.fullmatch("[0-9a-f]{32}", args.request) and args.request not in DENY_PREVIOUS
         and re.fullmatch("[0-9a-f]{64}", args.manifest_sha) and 30 <= args.budget <= 120,
         "EXACT_NEW_ZERO_GRES_SCOPE_AND_BUDGET")
    need(os.statvfs(HERE).f_flag & os.ST_RDONLY, "OBSERVER_SOURCE_ROOT_READONLY")
    pin_sources(args.manifest_sha)
    fd_guard()
    return args.parent + "." + step


def process_stat(raw):
    data = ident.parse_stat(raw)
    after_comm = raw.rsplit(b") ", 1)[1].split()
    data["PGID"] = int(after_comm[2])
    data["SID"] = int(after_comm[3])
    return data


class Session:
    """Restrict the existing owned-tree helper to a held new session and known descendants."""
    def __init__(self, pid, root):
        self.pid = pid
        self.root = root
        self.registry = {}
        self.root_unreaped = True
        self.refresh_count = 0

    def snapshot(self):
        rows = {}
        for entry in Path("/proc").iterdir():
            if not entry.name.isdecimal():
                continue
            try:
                if entry.stat().st_uid != os.getuid():
                    continue
                raw = (entry / "stat").read_bytes()
                data = process_stat(raw)
            except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError):
                continue
            if data["PID"] == int(entry.name):
                rows[data["PID"]] = data
        match = {pid for pid, row in rows.items()
                 if pid in self.registry and row["startticks"] == self.registry[pid]["startticks"]}
        # A live or zombie unreaped Popen root keeps the session ID reserved.
        if self.root_unreaped:
            match |= {pid for pid, row in rows.items() if row["SID"] == self.pid}
        count = -1
        while len(match) != count:
            count = len(match)
            match |= {pid for pid, row in rows.items() if row["PPID"] in match}
        need(len(match) <= 128, "BOUNDED_OWNED_SWIFT_SUBTREE")
        return {pid: {**rows[pid], "args": ()} for pid in match}

    def refresh(self):
        count = len(self.registry)
        own = self.snapshot()
        # The native registry tracks prior process identities. Never replace an old
        # identity with a PID reused by a different starttick in this session.
        for pid, row in own.items():
            if pid in self.registry:
                need(row["startticks"] == self.registry[pid]["startticks"], "OWNED_SCOPE_PID_REUSED")
            else:
                self.registry[pid] = {key: row[key] for key in ("PID", "PPID", "PGID", "startticks", "state")}
        active = owned.refresh(self.registry, self.root)
        need(len(self.registry) <= 128 and len(self.registry) >= count, "BOUNDED_REGISTRY")
        self.refresh_count += 1
        return {pid: row for pid, row in active.items() if row["state"] not in TERMINAL}


def poll_events(poller):
    return [mask for _, mask in poller.poll(0)] if poller is not None else None


def projected_wait(status):
    if status is None:
        return None
    return {"code": status.si_code, "status": status.si_status, "PID": status.si_pid}


class Reader:
    """Run the exact native same-FD classifier, retaining only one first-miss witness."""
    def __init__(self, output, resources):
        self.output = output
        self.resources = resources
        self.first = None
        self.first_live_missing = None
        self.watch = {}

    def keep(self, row, facts, before, watched):
        first_status = self.first is None
        first_live = self.first_live_missing is None and row["classification"] == "LIVE_MISSING_RSS"
        if not (first_status or first_live):
            return False
        info = dict(sample=self.resources["samples"]+1, same_proc_dirfd=True, stat_before=before,
                    projection=row.copy(), monotonic_ns=time.monotonic_ns(), flags_are_raw=True,
                    statm_substituted_for_VmRSS=False, **facts)
        fd, poller = watched
        verified = facts.get("stat_after") is not None and ident.valid_identity(facts["stat_after"], row)
        info["pidfd_identity_verified"] = bool(verified and fd is not None)
        if first_status:
            self.first = info
            write(self.output / "first-status-missing.json", info)
        if first_live:
            self.first_live_missing = info
            write(self.output / "first-live-missing.json", info)
        if fd is not None and verified:
            key = row["PID"], row["startticks"]
            if key in self.watch:
                os.close(self.watch[key][0])
            self.watch[key] = (fd, poller)
            return True
        return False

    def __call__(self, saved):
        directory = None
        before = None
        facts = {}
        descriptor, poller = None, None
        try:
            directory = os.open("/proc/" + str(saved["PID"]), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            need(os.fstat(directory).st_uid == os.getuid(), "OWNED_PROC_UID")
            before = ident.state(directory)

            def status_reader():
                nonlocal descriptor, poller
                raw = ident.read_dirfd(directory, "status", 65536)
                if (self.first is None or self.first_live_missing is None) and not any(
                        line.startswith(b"VmRSS:") for line in raw.splitlines()):
                    facts["status_SHA256"] = sha256(raw).hexdigest()
                    facts["status_bytes"] = len(raw)
                    facts["statm_at_status"] = ident.statm(directory)
                    descriptor, support = ident.make_pidfd(saved["PID"])
                    poller = support.pop("poll", None)
                    facts["pidfd"] = support
                    facts["pidfd_at_status_events"] = poll_events(poller)
                return raw

            def after_reader():
                after = ident.state(directory)
                if facts:
                    facts["stat_after"] = after
                    facts["statm_after"] = ident.statm(directory)
                    facts["pidfd_after_events"] = poll_events(poller)
                return after

            row = rss.checked_owned_rss(saved, before, status_reader, after_reader)
            if facts and self.keep(row, facts, before, (descriptor, poller)):
                descriptor = None
            return row
        except (FileNotFoundError, ProcessLookupError):
            row = rss.rss_record(saved, before, classification="ABSENT_DURING_SAMPLE")
            if facts:
                self.keep(row, facts, before, (descriptor, poller))
            return row
        finally:
            if descriptor is not None:
                os.close(descriptor)
            if directory is not None:
                os.close(directory)

    def close(self):
        for fd, _ in self.watch.values():
            os.close(fd)
        self.watch.clear()



def cold_result(request, step, returncode):
    path = R / "results" / ("training-gemma-resume21-cold-cache-" + request) / "result.json"
    if not path.is_file():
        return {"present": False, "actual_native_rows": 0, "verified": False}
    raw = path.read_bytes()
    need(0 < len(raw) <= 65536, "BOUNDED_FROZEN_LOADER_RECEIPT")
    child = json.loads(raw)
    fields = {name: child[name] for name in ("request", "step", "GPU", "planned_rows", "actual_native_rows",
              "model_loads", "actual_optimizer_updates", "passed", "pass_native", "source_manifest_SHA256")}
    ok = (returncode == 0 and child.get("private_scratch_removed") is True and fields ==
          {"request": request, "step": step, "GPU": 0, "planned_rows": 800, "actual_native_rows": 800,
           "model_loads": 0, "actual_optimizer_updates": 0, "passed": True, "pass_native": True,
           "source_manifest_SHA256": COLD_SHA})
    return {"present": True, "SHA256": sha256(raw).hexdigest(), "bytes": len(raw),
            "actual_native_rows": fields["actual_native_rows"], "verified": ok,
            "private_scratch_removed": child.get("private_scratch_removed") is True}


def detail(error):
    text = str(error)
    return dict(type=type(error).__name__, errno=getattr(error, "errno", None),
                code=text if re.fullmatch("[A-Z0-9_]{1,120}", text) else None,
                message_SHA256=sha256(text.encode("utf8", "replace")).hexdigest())


def reap_evidence(child):
    observed = os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    need(observed is None or observed.si_pid == child.pid, "WAITID_EXACT_OWN_CHILD")
    return projected_wait(observed)


def run(args):
    step = admission(args)
    out = R / "results" / ("gemma-swift-loader-rss-exit-" + args.request)
    cold = R / "results" / ("training-gemma-resume21-cold-cache-" + args.request)
    need(not os.path.lexists(cold), "FROZEN_CHILD_OUTPUT_MUST_BE_NEW")
    out.mkdir(mode=0o700)
    started = time.monotonic()
    deadline = started + args.budget + 6
    resources = dict(samples=0, sampled_group_peak_RSS_bytes=0, soft_limit_exceeded=False,
                     soft_limit_bytes=rss.RSS_SOFT_BYTES, hard_limit=False)
    report = dict(request=args.request, step=step, planned_rows=800, actual_GPU=0, actual_model_loads=0,
                  optimizer_updates=0, previous_5358_native_cpu_result_SHA256=PRIOR_COLD_RESULT,
                  original_5372_causality_proved=False, production_rss_policy_replaced=False,
                  current_result_training_GO=False, sample_sleep_seconds=INTERVAL,
                  monitor_diagnostic_only=True, no_synthetic_controls=True, passed=False)
    reader = Reader(out, resources)
    write(out / "intent.json", {"request": args.request, "step": step, "bundle_SHA256": args.manifest_sha,
                              "budget_seconds": args.budget, "rounds": 1, "replay": False})
    child = None
    session = None
    anchor = None
    original_snapshot = owned.snapshot
    original_predicate = owned.native_command
    exceptions = []
    cleanup = {}
    first_rejected = None
    timer = []
    ready = None
    rc = None

    def stop(*_):
        raise TimeoutError("EXACT_OUTER_OBSERVER_TERMINATION")

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        command = [sys.executable, "-B", "-u", "-c", BOOTSTRAP, str(HERE / "cold/probe.py"),
                   "--request", args.request, "--parent", args.parent, "--node", args.node,
                   "--manifest-sha", COLD_SHA, "--budget", str(args.budget)]
        with (out / "loader.stdout.private").open("xb") as stdout, (out / "loader.stderr.private").open("xb") as stderr:
            child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, start_new_session=True)
            anchor = {"PID": child.pid, "PGID": child.pid, "start_new_session": True}
            session = Session(child.pid, out)
            owned.snapshot = session.snapshot
            owned.native_command = lambda argv, root: False
            initial = session.snapshot().get(child.pid)
            need(initial is not None and initial["PPID"] == os.getpid() and initial["PGID"] == initial["SID"] == child.pid,
                 "HELD_NATIVE_CHILD_STARTTICKS_AND_SESSION")
            session.refresh()
            report["child_identity"] = {key: initial[key] for key in ("PID","startticks","PPID","PGID","SID")}
            write(out / "child-owner.json", report["child_identity"])
            child.stdin.write(b"GO\n")
            child.stdin.flush()
            child.stdin.close()
            while True:
                need(time.monotonic() < deadline, "ORIGINAL_BOUNDED_LOADER_DEADLINE")
                session.refresh()
                timer.append(time.monotonic_ns())
                try:
                    below = rss.sample_group_rss(session.registry, resources, reader=reader)
                    need(below, "ORIGINAL_RSS_SOFT_CAP")
                except ValueError as error:
                    if str(error) != "OWNED_RSS_SCHEMA_OR_PERSISTENT_MISSING":
                        raise
                    if first_rejected is None:
                        first_rejected = {"sample": resources["samples"],
                                          "failure": resources.get("RSS_last_failure")}
                        write(out / "first-production-policy-rejection.json", first_rejected)
                need(all((out / item).stat().st_size <= 16 << 20
                         for item in ("loader.stdout.private", "loader.stderr.private")), "BOUNDED_CHILD_LOGS")
                ready = reap_evidence(child)
                if ready is not None:
                    break
                time.sleep(min(INTERVAL, max(0, deadline-time.monotonic())))
            cleanup["waitid_before_reap"] = ready
            cleanup["active_before_normal_reap"] = len(session.refresh())
            if cleanup["active_before_normal_reap"] == 0:
                rc = child.wait(timeout=2)
                session.root_unreaped = False
                cleanup["normal_direct_wait"] = ready["code"] == os.CLD_EXITED and ready["status"] == rc
    except BaseException as error:
        exceptions.append(detail(error))
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            # Retain the anchor until the held cleanup has returned. Never act on a detached stale PGID.
            held = held_child.cleanup_held(child, anchor, time.time()+8)
            cleanup["held"] = held
            rc = held["returncode"]
        except BaseException as error:
            cleanup["held_failure"] = detail(error)
        try:
            if session is not None:
                session.root_unreaped = child.returncode is None
                cleanup["tree"] = owned.cleanup(session.registry, out, grace=1)
                cleanup["post_census_live"] = len(session.refresh())
                cleanup["seen_identities"] = len(session.registry)
                write(out / "owned-registry-final.json", session.registry)
        except BaseException as error:
            cleanup["tree_failure"] = detail(error)
        finally:
            owned.snapshot, owned.native_command = original_snapshot, original_predicate
            cleanup["miss_owned_pidfd_at_final_wait"] = [
                dict(PID=pid, startticks=startticks, events=poll_events(poll))
                for (pid, startticks), (fd, poll) in reader.watch.items()]
            reader.close()
            signal.signal(signal.SIGTERM, previous)
    try:
        report["child_receipt"] = cold_result(args.request, step, rc)
        fd_guard()
    except Exception as error:
        exceptions.append(detail(error))
    report.update(returncode=rc, cleanup=cleanup, errors=exceptions, resources=resources,
                  production_RSS_policy_would_reject=first_rejected,
                  first_status_missing=reader.first is not None, first_live_missing=reader.first_live_missing is not None,
                  process_snapshot_read_cmdlines=False,
                  wall_seconds=time.monotonic()-started)
    deltas = [(b-a)/1e6 for a,b in zip(timer, timer[1:])]
    report["measured_cadence_ms"] = {"intervals": len(deltas), "min": min(deltas, default=None),
                                     "max": max(deltas, default=None)}
    report["passed"] = (not exceptions and rc == 0 and resources["samples"] > 0
                         and report.get("child_receipt", {}).get("verified") is True
                         and cleanup.get("normal_direct_wait") is True
                         and cleanup.get("held", {}).get("reaped") is True
                         and "held_failure" not in cleanup and "tree_failure" not in cleanup
                         and cleanup.get("post_census_live") == 0
                         and cleanup.get("tree") == {"owned_processes_remaining": 0, "termination_needed": False})
    pin = write(out / "result.json", report)
    print(json.dumps({"request": args.request, "step": step, "passed": report["passed"], "result_SHA256": pin,
                      "first_status_missing": report["first_status_missing"], "first_live_missing": report["first_live_missing"],
                      "actual_native_rows": report.get("child_receipt", {}).get("actual_native_rows", 0),
                      "GPU": 0, "training_GO": False}, sort_keys=True), flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for word in ("request", "parent", "node", "manifest-sha"):
        parser.add_argument("--" + word, required=True)
    parser.add_argument("--budget", type=int, default=120)
    os.umask(0o077)
    args = parser.parse_args()
    try:
        raise SystemExit(run(args))
    except (OSError, ValueError) as error:
        print(json.dumps({"request": args.request, "passed": False, "admission": detail(error),
                          "GPU": 0, "training_GO": False}, sort_keys=True))
        raise SystemExit(2)
