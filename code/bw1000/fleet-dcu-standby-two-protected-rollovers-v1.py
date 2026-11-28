"""Renew two expired direct workers while preserving the unrelated CPU steps."""

from datetime import datetime
from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import time


RESULTS = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014/results")
SOURCE = RESULTS / "training80-n03-reclaim-bridge-a5362d962be24077a8a025544464e409"
PROBE = SOURCE / "collect_training80_dispatch_snapshot.py"
CONTROLLER = SOURCE / "standby_controller.py"
WORKER = SOURCE / "standby_worker.py"
PINS = {
    PROBE: "3e1b069f93219a165cc19431a54b47bc6044cf54c557e941f5bde797f3404078",
    CONTROLLER: "be504e7670b40d77e503c60c93d76bf2a75003768d764d54884c5f8272976bba",
    WORKER: "dc8820e17b8d4d2886325c6093ad8884e6a5a1085e0eedd40eb53cfb12235059",
}
PORTS = [43843, 43844]
PYTHON = "/usr/local/python3.12/bin/python3"
COLS = "JobIDRaw,JobName%128,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End"
PCI = re.compile(r"[a-f0-9]{4}:[a-f0-9]{2}:[a-f0-9]{2}\.[0-7]")
HOST = re.compile(r"f\d{2}r\d+n\d{2}")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, limit, expected=None):
    need(path.resolve(strict=True) == path and stat.S_ISREG(path.lstat().st_mode),
         "expected canonical regular artifact")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    need(0 < len(data) <= limit and (expected is None or sha256(data).hexdigest() == expected),
         "artifact size or identity differs")
    return data


def query(*argv):
    for delay in (0, .35, .75, 1.25):
        if delay:
            time.sleep(delay)
        result = subprocess.run(argv, capture_output=True, timeout=9, check=True)
        if not result.stderr and len(result.stdout) <= 2 << 20:
            return result.stdout.decode().splitlines()
    raise ValueError(f"Slurm query is incomplete: {argv[0]} stderr SHA256 {sha256(result.stderr).hexdigest()}")


def fields(line):
    pairs = [part.split("=", 1) for part in line.split() if "=" in part]
    result = dict(pairs)
    need(len(result) == len(pairs), "duplicate controller field")
    return result


def nodes(expression):
    values = [expression] if HOST.fullmatch(expression) else query("scontrol", "show", "hostnames", expression)
    need(values and len(values) == len(set(values)) and all(HOST.fullmatch(v) for v in values),
         "unresolved controller placement")
    return set(values)


def accounting(parent, start):
    raw = query("sacct", "-nP", "-S", start, "-j", parent, "-o", COLS)
    rows = [row.split("|") for row in raw]
    need(all(len(row) == 9 for row in rows), "invalid Slurm accounting columns")
    return rows


def live_node(parent, node):
    jobs = query("scontrol", "show", "job", parent, "--oneliner")
    need(len(jobs) == 1, "ambiguous owned allocation")
    job = fields(jobs[0])
    need(job["JobId"] == parent and job["JobState"] == "RUNNING"
         and job["UserId"].endswith(f"({os.getuid()})")
         and "gres/dcu=320" in job["AllocTRES"].split(","), "parent ownership changed")
    roster = nodes(job["NodeList"])
    need(len(roster) == 40 and node in roster, "parent roster changed")
    result = {}
    for line in query("scontrol", "show", "step", parent, "--oneliner"):
        row = fields(line)
        handle = row["StepId"]
        need(re.fullmatch(parent + r"\.(?:\d+|batch|extern)", handle), "unexpected Slurm step")
        if handle.endswith((".batch", ".extern")):
            continue
        placement = nodes(row["NodeList"])
        need(placement <= roster and handle not in result, "ambiguous owned step placement")
        if node in placement:
            result[handle] = row
    queued = set()
    for line in query("squeue", "--steps", "-h", "-j", parent, "-o", "%i|%N"):
        handle, expression = line.split("|", 1)
        need(re.fullmatch(parent + r"\.(?:\d+|batch|extern)", handle), "unexpected queued step")
        if handle.endswith((".batch", ".extern")):
            continue
        placement = nodes(expression)
        need(placement <= roster, "unresolved queued step")
        if node in placement:
            queued.add(handle)
    return result, queued


def allowable_cpu(row, protected, allow_live_controls):
    properties = [row.get(key) for key in ("Name", "State", "TRES")]
    if row["StepId"] in protected:
        return properties == protected[row["StepId"]]
    return bool(allow_live_controls and properties[0]
                and re.fullmatch(r"training80-standby-compute-[a-f0-9]{12}", properties[0])
                and properties[1:] == ["RUNNING", "cpu=2,mem=2G,node=1"]
                and row.get("Nodes") == row.get("Tasks") == "1" and row.get("CPUs") == "2")


def scheduler_gate(parent, node, policy):
    rows, queue = live_node(parent, node)
    need(all(row["NodeList"] == node and allowable_cpu(row, policy["protected"],
                                                      policy["allow_live_controls"])
             for row in rows.values()), "nontrivial active step covers target node")
    need(queue <= rows.keys() and all(rows[step]["State"] == "RUNNING" for step in queue),
         "unpaired or terminal-looking live queue step")
    return sorted(rows)


def predecessor(policy, history):
    item = policy["predecessor"]
    node, parent, handle = (item[key] for key in ("node", "parent", "step"))
    old = RESULTS / ("training80-dcu-standby-" + item["original_group"])
    target = old / node
    expected = json.loads(read(target / "expected.json", 16384, item["expected_SHA256"]))
    terminal_bytes = read(target / "terminal.json", 16384, policy["terminal_SHA256"])
    terminal = json.loads(terminal_bytes)
    worker = json.loads(read(target / "worker.json", 16384, item["worker_SHA256"]))
    need((expected["parent"], expected["node"], expected["label"], expected["seconds"],
          expected["request"]) == (parent, node, item["label"], item["budget_seconds"], item["original_group"])
         and terminal["state"] == "WORKER_RETURNED" and terminal["step"] == handle
         and terminal["node"] == node and worker["synthetic"] is True
         and worker["step"] == handle and worker["node"] == node
         and int(worker["epoch"] + expected["seconds"]) == item["probable_end"],
         "predecessor filesystem evidence differs")
    rows = [row for row in history if row[0] == handle]
    need(len(rows) == 1 and rows[0][1:4] == [item["label"], "COMPLETED", "0:0"]
         and rows[0][5:7] == [node, "cpu=8,gres/dcu=8,mem=16G,node=1"], "predecessor did not return")
    end = datetime.fromisoformat(rows[0][8] + "+00:00").timestamp()
    need(item["probable_end"] - 1 <= terminal["epoch"] <= end + 2 <= time.time() + 2,
         "predecessor terminal chronology differs")
    pci = expected["pci"]
    need(len(pci) == len(set(pci)) == 8 and all(PCI.fullmatch(v) for v in pci),
         "predecessor PCI identity missing")
    return rows[0], pci, sha256(terminal_bytes).hexdigest()


def probe(parent, node, pci, token, since):
    label = "training80-admit-" + token
    args = ["srun", "--threads=1", "--jobid=" + parent, "--job-name=" + label, "--exact", "--immediate=5",
            "--nodes=1", "--ntasks=1", "--nodelist=" + node, "--cpus-per-task=1", "--mem=256M",
            "--gres=none", "--time=00:01:00", "--kill-on-bad-exit=1", PYTHON, "-B", str(PROBE),
            "node", token, parent, json.dumps(PORTS)]
    result = subprocess.run(args, capture_output=True, timeout=24, check=True)
    need(len(result.stderr) <= 2048 and 0 < len(result.stdout) <= 8192, "physical preflight output differs")
    row = json.loads(result.stdout)
    need(row["node"] == node and row["parent"] == parent and row["request_id"] == token
         and row["observer_uid"] == os.getuid() and re.fullmatch(parent + r"\.\d+", row["step"])
         and sorted(row["PCIs"]) == sorted(pci) and row["ports_checked"] == PORTS
         and row.get("probe_error") is None and row["occupied_requested_ports"] == []
         and type(row["kfd_process_count"]) is type(row["own_device_fd_process_count"]) is int
         and row["kfd_process_count"] == row["own_device_fd_process_count"] == 0,
         "fresh physical ownership or PCI evidence differs")
    until = time.monotonic() + 9
    while time.monotonic() < until:
        found = [v for v in accounting(parent, since) if v[0] == row["step"]]
        if len(found) == 1 and found[0][1:4] == [label, "COMPLETED", "0:0"]:
            need(found[0][5:7] == [node, "cpu=1,mem=256M,node=1"], "preflight allocated GPU or wrong node")
            return dict(step=row["step"], SHA256=sha256(result.stdout).hexdigest(), accounting=found[0],
                        stderr_SHA256=sha256(result.stderr).hexdigest(), stderr_bytes=len(result.stderr))
        time.sleep(.4)
    raise ValueError("zero-GRES terminal unavailable")


def renew(policy, publication):
    item = policy["predecessor"]
    node, parent, retired = (item[key] for key in ("node", "parent", "step"))
    request = policy["request"]
    need(re.fullmatch(r"[a-f0-9]{32}", request) and re.fullmatch(r"[a-f0-9]{40}", publication),
         "invalid fixed scope")
    since = "2026-11-28T00:00:00"
    root = RESULTS / ("training80-dcu-standby-" + request)
    label = f"training80-dcu-standby-{request[:12]}-{node}"
    token = sha256((request + ":owner-preflight").encode()).hexdigest()[:32]
    lock_fd = os.open(RESULTS / ".training80-dcu-standby.lock", os.O_RDWR | os.O_NOFOLLOW)
    with os.fdopen(lock_fd, "rb+") as lock:
        need(stat.S_ISREG(os.fstat(lock.fileno()).st_mode), "not the original regular shared lock")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(not any(os.environ.get(key) for key in ("SLURM_OVERLAP", "SRUN_OVERLAP")),
             "inherited Slurm overlap")
        past = accounting(parent, since)
        original, pci, predecessor_terminal_sha = predecessor(policy, past)
        need(not os.path.lexists(root) and not any(row[1] in (label, "training80-admit-" + token)
                                                 for row in past), "existing exact namespace")
        before = scheduler_gate(parent, node, policy)
        checked = probe(parent, node, pci, token, since)
        after = scheduler_gate(parent, node, policy)
        worker = read(WORKER, 16384, PINS[WORKER])
        controller = read(CONTROLLER, 32768, PINS[CONTROLLER])
        control = {"__name__": "qualified_standby_controller"}
        exec(compile(controller, str(CONTROLLER), "exec"), control)
        root.mkdir(mode=0o700)
        control["write"](root, "intent.json", dict(request=request, publication=publication,
            parent=parent, node=node, nodes=[node], synthetic=True, replay_allowed=False,
            predecessor=retired, predecessor_accounting=original,
            predecessor_terminal_SHA256=predecessor_terminal_sha, fresh_physical=checked,
            preserved_before=before, preserved_after=after))
        with (root / "worker.py").open("xb") as stream:
            stream.write(worker)
            stream.flush()
            os.fsync(stream.fileno())
        record = control["spawn"](root, node, {"parent": parent, "pci": pci}, 10800, request)
        need(record["label"] == label and record["node"] == node, "launch record identity differs")
        reply = dict(request=request, finished_predecessor=retired, node=node, parent=parent,
                     physical=checked, preserved_CPU_steps=after, submission=record,
                     synthetic=True, rc=0, running_confirmed=False)
        control["write"](root, "submission-receipt.json", reply)
        return reply


def run(claim, publication):
    policies = claim["nodes"]
    scope_sizes = {"bw1000.training80.protected_rollovers.v1": 2,
                   "bw1000.training80.rejected_controller_recovery.v1": 15,
                   "bw1000.training80.read_admission_recovery.v1": 13,
                   "bw1000.training80.physical_projection_recovery.v1": 8}
    need(len(policies) == scope_sizes.get(claim["schema"])
         and len({policy["predecessor"]["node"] for policy in policies}) == len(policies)
         and len({policy["request"] for policy in policies}) == len(policies),
         "unexpected published scope")
    os.umask(0o077)
    os.environ.update(TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="standard")
    read(PROBE, 65536, PINS[PROBE])
    results = {}
    for policy in policies:
        node = policy["predecessor"]["node"]
        try:
            results[node] = renew(policy, publication)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            results[node] = dict(request=policy["request"], error=type(error).__name__,
                                 message=str(error) if type(error) is ValueError else None,
                                 error_SHA256=sha256(str(error).encode()).hexdigest())
    return results


def scheduled(claim, publication, window):
    need(claim["schema"] == "bw1000.training80.scheduled_direct_rollovers.v1"
         and len(claim["nodes"]) == 16
         and len({item["request"] for item in claim["nodes"]}) == 16
         and len({item["predecessor"]["node"] for item in claim["nodes"]}) == 16,
         "unexpected scheduled direct scope")
    ordinals = claim["windows"][window]
    need(ordinals and all(type(i) is int and 0 <= i < 16 for i in ordinals)
         and len(ordinals) == len(set(ordinals)), "unexpected scheduled direct window")
    os.umask(0o077)
    os.environ.update(TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="standard")
    read(PROBE, 65536, PINS[PROBE])
    result = {}
    for ordinal in ordinals:
        policy = claim["nodes"][ordinal]
        old = policy["predecessor"]
        earliest = old["probable_end"] + 4
        node = old["node"]
        if earliest > time.time() + 160:
            result[node] = {"error": "outside one finite dispatch", "GPU_submit_attempted": False}
            continue
        time.sleep(max(0, earliest - time.time()))
        stop_waiting = time.monotonic() + 22
        try:
            while True:
                rows = accounting(old["parent"], "2026-11-28T00:00:00")
                seen = [row for row in rows if row[0] == old["step"]]
                if len(seen) == 1 and seen[0][2] not in ("PENDING", "RUNNING", "COMPLETING"):
                    break
                need(time.monotonic() < stop_waiting, "predecessor terminal still pending")
                time.sleep(.8)
            result[node] = renew(policy, publication)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            result[node] = dict(request=policy["request"], error=type(error).__name__,
                                message=str(error) if type(error) is ValueError else None,
                                error_SHA256=sha256(str(error).encode()).hexdigest())
    return result
