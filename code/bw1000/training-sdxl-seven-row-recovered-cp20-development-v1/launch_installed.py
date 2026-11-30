"""Replace one identified synthetic Slurm step with the installed evaluation."""

from base64 import b64decode, b64encode
from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time
from types import ModuleType


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
RESULTS = ROOT / "results"
PARENT, NODE, UID = "1103606", "f13r1n19", 154459
RUN, WIRE = "cd70ab8c620b408eb113a45f9efea660", "23bcbd7f6acc4b24ab868a0b02b461e2"
STAGE = "61051d48e96f406eaf12601380ede65c"
STANDBY = "85d1fba926c540b585d7624d0c82fc3f"
STEP, NAME = PARENT + ".6056", "training80-dcu-standby-85d1fba926c5-" + NODE
INSTALLED = ROOT / "incoming" / ("sdxl-recovered-cp20-dev-static-" + STAGE)
PRE = RESULTS / ("sdxl-recovered-cp20-dev-static-" + STAGE)
OUT = RESULTS / ("sdxl-recovered-cp20-six-ingress-carrier-" + RUN)
OLD = RESULTS / ("training80-dcu-standby-" + STANDBY)
ENV = dict(os.environ, LC_ALL="C", TZ="UTC")
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY"}
ROSTERS = {
    "user_hold": "96b757b338e00c80c092ccc67550355bc6f15986ada79d0d0420a3c9e79155c5",
    "infiniops_hold": "65437bf88dc7a78adc8f50891eeac7638b248f07d79fc8da5c1fdf0eb623ff45",
    "ordinary_roster": "7c34e3cdfa361b2f46338aeb70ee6c43584d33549fd093621e44d78226995cf7",
}
COLUMNS = "JobIDRaw,JobName%120,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End"


def need(ok, code):
    if not ok:
        raise ValueError(code)


def digest(body):
    return sha256(body).hexdigest()


def read(path, cap, pin):
    before = path.lstat()
    need(stat.S_ISREG(before.st_mode) and path.resolve(strict=True) == path and 0 < before.st_size <= cap,
         "EXACT_BOUNDED_TARGET_FILE")
    body = path.read_bytes()
    need(len(body) == before.st_size and digest(body) == pin, "EXACT_TARGET_FILE_SHA256")
    return body


def wire(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def write(path, value):
    with path.open("xb") as stream:
        stream.write(wire(value))
        stream.flush()
        os.fsync(stream.fileno())


def query(args, timeout=10):
    body = subprocess.check_output(args, timeout=timeout, env=ENV, text=True)
    need(len(body) <= 4 << 20, "BOUNDED_SCHEDULER_VIEW")
    return body


def fields(line):
    return dict(part.split("=", 1) for part in line.split() if "=" in part)


def target_steps():
    rows = query(["scontrol", "show", "step", PARENT, "--oneliner"]).splitlines()
    active = []
    for row in rows:
        f = fields(row)
        step = f.get("StepId", "")
        if not re.fullmatch(PARENT + r"\.\d+", step):
            continue
        members = f.get("NodeList") or f.get("Nodes")
        need(members is not None, "CONTROLLER_NODE_LIST_MISSING")
        if members == NODE or (not re.fullmatch(r"f\d+r\d+n\d+", members) and NODE in
                               query(["scontrol", "show", "hostnames", members]).splitlines()):
            active.append(step)
    return active


def accounting(step):
    rows = [line.split("|") for line in query(
        ["sacct", "-n", "-P", "-j", step, "-S", "2026-11-30", "-o", COLUMNS]).splitlines()]
    direct = [row for row in rows if row[0] == step]
    need(len(direct) == 1 and len(direct[0]) == 9 and direct[0][5] == NODE, "EXACT_NUMBERED_ACCOUNTING")
    return direct[0]


def prove_worker(worker):
    pid = worker["worker_pid"]
    need(type(pid) is int and pid > 1, "EXACT_STANDBY_PID")
    probe = """import json,os,socket,sys
from pathlib import Path
pid=int(sys.argv[1])
p=Path('/proc')/str(pid)
first=(p/'stat').read_text().rsplit(')',1)[1].split()
args=(p/'cmdline').read_bytes().split(bytes([0]))
group=(p/'cgroup').read_text()
last=(p/'stat').read_text().rsplit(')',1)[1].split()
assert p.stat().st_uid == 154459 and first[19] == last[19] and last[0] not in ('Z','X')
assert socket.gethostname().split('.')[0]=='f13r1n19' and '/job_1103606/step_6056/' in group.replace(chr(10),'/')
assert any(z.endswith(b'/training80-dcu-standby-85d1fba926c540b585d7624d0c82fc3f/worker.py') for z in args)
assert not os.environ.get('SLURM_STEP_GPUS')
print(json.dumps(dict(pid=pid,startticks=int(last[19]),node='f13r1n19',worker_step='1103606.6056',observation_step=os.environ['SLURM_STEP_ID'])))
"""
    args = ["srun", "--threads=1", "--jobid=" + PARENT, "--job-name=sdxl-cp20-standby-recheck-" + RUN[:12],
            "--exact", "--immediate=5", "--nodes=1", "--ntasks=1", "--nodelist=" + NODE, "--cpus-per-task=1",
            "--mem=512M", "--gres=none", "--time=00:01:00", "--kill-on-bad-exit=1",
            "/usr/local/python3.12/bin/python3", "-I", "-S", "-B", "-c", probe, str(pid)]
    value = json.loads(query(args, timeout=30))
    need(value["worker_step"] == STEP and value["pid"] == pid and value["node"] == NODE
         and value["startticks"] > 0, "EXACT_OWNED_SYNTHETIC_CGROUP")
    return value


def launch(payload):
    need(os.geteuid() == UID and REQUEST == WIRE and re.fullmatch("[a-f0-9]{40}", PUBLICATION),
         "EXACT_PROJECT_TRANSPORT_AND_PUBLICATION")
    need(set(payload) == set(ROSTERS), "EXACT_THREE_PLACEMENT_ROSTERS")
    for key, pin in ROSTERS.items():
        value = b64decode(payload[key], validate=True)
        need(digest(value) == pin, "EXACT_FROZEN_PLACEMENT_ROSTER")
        data = json.loads(value)
        nodes = data["nodes"] if key != "ordinary_roster" else [x["predecessor"]["node"] for x in data["policies"]]
        need(NODE not in nodes, "TARGET_NODE_RESERVED")
    source_pin = "418b32af3f6b09546489aeef01f1c8812c35623955ce346d4bc8c228d0cc951b"
    book = json.loads(read(INSTALLED / "FULL_SOURCE_FILES.json", 65536, source_pin))
    files = {key: read(INSTALLED / key, 262144, item["SHA256"]) for key, item in book.items()}
    need(len(files) == 11 and all(len(files[n]) == item["bytes"] for n, item in book.items()), "EXACT_SOURCE_INVENTORY")
    proof = json.loads(read(PRE / "outcome.json", 65536, "03ef797fbeefb3b8d7f2ea19287afbe6b89fa7a5733438f6ce81e74116e0cb24"))
    need(proof["static_pass"] is True and proof["planned_GPU_requests"] == 0, "EXACT_COMPLETED_STATIC_SCREEN")
    cpu_row = accounting("1103606.6057")
    need(cpu_row[1:4] == ["sdxl-cp20-six-ingress-61051d48e96f", "COMPLETED", "0:0"]
         and cpu_row[6] == "cpu=2,mem=4G,node=1", "EXACT_STATIC_ZERO_GRES_ACCOUNTING")
    owner = ModuleType("installed_sdxl_cp20_development_owner")
    owner.__file__ = str(INSTALLED / "owner.py")
    exec(compile(files["owner.py"], owner.__file__, "exec"), owner.__dict__)
    stamp = [18024183663, 8192, 1792062161000000000, 1792062162000000000]
    need(owner.stamp() == stamp, "EXACT_ORIGINAL_DTK_IMAGE")
    scope = owner.scope(RUN)
    old = json.loads(read(OLD / "submission-receipt.json", 131072, "6f03f053b174a83dcdc6d991280f6a918a540649f801b7eaacdfabe1352e8505"))
    worker = json.loads(read(OLD / NODE / "worker.json", 16384, "1259eda4fba2023e9439a5af4f76f81eb4abb824aaf3b258e8fb202060e7f393"))
    expected = json.loads(read(OLD / NODE / "expected.json", 16384, "76cba39a49671120bbe8c1d11831a222b7d3c8e3b3018e47a87d7991521a3a92"))
    matches = [entry for entry in old["submit_records"] if entry["node"] == NODE]
    need(old["synthetic"] is worker["synthetic"] is True and worker["step"] == STEP and expected["label"] == NAME
         and len(matches) == 1 and matches[0]["label"] == NAME and matches[0]["parent"] == PARENT
         and sorted(worker["pci"]) == sorted(expected["pci"]), "ORIGINAL_EXACT_PROJECT_SYNTHETIC_OWNER")

    lock_path = RESULTS / ".training80-dcu-standby.lock"
    fd = os.open(lock_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        entry = os.fstat(fd)
        need(stat.S_ISREG(entry.st_mode) and entry.st_uid == UID, "EXACT_PROJECT_PLACEMENT_LOCK")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(not os.path.lexists(scope) and not os.path.lexists(OUT), "EXACT_ONCE_NEW_NATIVE_SCOPE")
        job = fields(query(["scontrol", "show", "job", PARENT, "--oneliner"]))
        need(job["JobState"] == "RUNNING" and job["UserId"].endswith(f"({UID})") and NODE in
             query(["scontrol", "show", "hostnames", job["NodeList"]]).splitlines(), "EXACT_CURRENT_PARENT_NODE")
        before = accounting(STEP)
        need(before[1:4] == [NAME, "RUNNING", "0:0"] and before[6] == "cpu=8,gres/dcu=8,mem=16G,node=1"
             and target_steps() == [STEP], "EXACT_SOLE_RUNNING_SYNTHETIC_STEP")
        live = prove_worker(worker)
        need(target_steps() == [STEP] and accounting(STEP)[1:4] == [NAME, "RUNNING", "0:0"],
             "RECHECK_SOLE_RUNNING_SYNTHETIC_STEP")
        OUT.mkdir(mode=0o700)
        write(OUT / "signal-once.json", dict(request=RUN, transport=WIRE, publication=PUBLICATION,
                                            source_manifest_SHA256=source_pin, synthetic_step=STEP, live=live))
        subprocess.run(["scancel", "--signal=TERM", STEP], env=ENV, check=True, timeout=12,
                       stdin=subprocess.DEVNULL, capture_output=True)
        deadline = time.monotonic() + 45
        while True:
            after = accounting(STEP)
            if after[2].split(" by ", 1)[0] in TERMINAL and after[8] != "Unknown" and not target_steps():
                break
            need(time.monotonic() < deadline, "ORIGINAL_SYNTHETIC_TERMINAL_PENDING")
            time.sleep(min(1.5, deadline - time.monotonic()))
        write(OUT / "terminal-original.json", after)
        claim = dict(ROSTERS, request=RUN, transport=WIRE, parent=PARENT, node=NODE, planned_new_slots=6,
                     image_stamp=stamp, GPU_GO=True, source={key: digest(value) for key, value in files.items()})
        body = wire(claim)
        package = dict(payload, claim=b64encode(body).decode(),
                       files={key: b64encode(value).decode() for key, value in files.items()})
        write(OUT / "owner-start-once.json", dict(request=RUN, native_claim_SHA256=digest(body)))
        record = owner.start(package, digest(body), PUBLICATION)
        write(OUT / "owner-receipt.json", record)
        return dict(request=WIRE, evaluation_request=RUN, kind="OWNER_STARTED", replaced=after, owner=record)
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        result = launch(json.load(sys.stdin))
    except Exception as error:
        code = str(error)
        result = dict(request=REQUEST, evaluation_request=RUN, kind="STOPPED_RECONCILE_ORIGINAL", type=type(error).__name__,
                      code=code if re.fullmatch("[A-Z0-9_]{5,140}", code) else None, error_SHA256=digest(code.encode()),
                      signal_intent=(OUT / "signal-once.json").exists(), owner_intent=(OUT / "owner-start-once.json").exists())
    print(wire(result).decode(), end="", flush=True)
