"""Replace the bound interruptible worker and admit one SDXL continuation."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
PYTHON = "/usr/local/python3.12/bin/python3"
PARENT, NODE = "1194900", "f13r3n03"
FIELDS = "JobIDRaw,JobName%120,State,ExitCode,ElapsedRaw,NodeList,AllocTRES%160,Start,End"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def query(*args):
    child = subprocess.run(args, capture_output=True, text=True, timeout=10)
    require(child.returncode == 0, "SLURM_READ_FAILED")
    return child.stdout.splitlines()


def fields(line):
    return dict(item.split("=", 1) for item in line.split() if "=" in item)


def members(expression):
    if re.fullmatch(r"f[0-9]+r[0-9]+n[0-9]+", expression):
        return [expression]
    return query("scontrol", "show", "hostnames", expression)


def current():
    [parent] = map(fields, query("scontrol", "show", "job", PARENT, "-o"))
    [queued] = query("squeue", "-h", "-j", PARENT, "-o", "%i|%T|%N")
    jid, state, names = queued.split("|")
    require(parent["JobId"] == jid == PARENT and parent["JobState"] == state == "RUNNING"
            and parent["UserId"].endswith(f"({os.getuid()})")
            and "gres/dcu=320" in parent["AllocTRES"].split(",")
            and NODE in members(parent["NodeList"]) and NODE in members(names), "CURRENT_OWNED_PARENT")
    numbered = re.compile(re.escape(PARENT) + r"\.\d+")
    control, queue = {}, {}
    for row in map(fields, query("scontrol", "show", "step", PARENT, "-o")):
        step = row["StepId"]
        if numbered.fullmatch(step) and NODE in members(row["NodeList"]):
            require(row["NodeList"] == NODE and step not in control, "EXACT_SINGLE_NODE_CONTROL_STEP")
            control[step] = (row.get("Name", row.get("JobName")), row["State"])
    for line in query("squeue", "--steps", "-h", "-j", PARENT, "-o", "%i|%j|%N"):
        step, name, names = line.split("|")
        if numbered.fullmatch(step) and NODE in members(names):
            require(names == NODE and step not in queue, "EXACT_SINGLE_NODE_QUEUE_STEP")
            queue[step] = name
    return control, queue


def accounting(handle):
    return [row for line in query("sacct", "-n", "-P", "-j", handle, "--format=" + FIELDS)
            if len(row := line.split("|")) == 9 and row[0] == handle]


def read(path, expected=None):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 128 << 10, "BOUNDED_ORIGINAL_FILE")
    raw = path.read_bytes()
    require(expected is None or sha256(raw).hexdigest() == expected, "EXACT_ORIGINAL_FILE_SHA")
    return raw


def save(path, value):
    raw = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(raw).hexdigest()


def verify_holder(claim):
    request, handle = claim["standby_request"], claim["standby_step"]
    label = "training80-dcu-standby-" + request[:12] + "-" + NODE
    folder = ROOT / "results" / ("training80-dcu-standby-" + request) / NODE
    worker = json.loads(read(folder / "worker.json"))
    expected = json.loads(read(folder / "expected.json"))
    submitted = json.loads(read(folder / "submit.json"))
    pci = sorted(worker["pci"])
    require(request == expected["request"] and worker["step"] == handle and worker["synthetic"] is True
            and worker["node"] == expected["node"] == submitted["node"] == NODE
            and expected["parent"] == submitted["parent"] == PARENT
            and expected["label"] == submitted["label"] == label
            and len(pci) == len(set(pci)) == 8 and pci == sorted(expected["pci"]), "EXACT_OWNED_STANDBY_SOURCE")
    return label, folder, worker, pci


def exclusive_interruptible_holder(control, queue, step, label):
    """Slurm may omit a live step from its queue view."""
    return control == {step: (label, "RUNNING")} and queue in ({}, {step: label})


def release(claim, audit, label, folder, worker):
    step = claim["standby_step"]
    [row] = accounting(step)
    require(row[1] == label and row[5] == NODE and "gres/dcu=8" in row[6].split(","), "EXACT_STANDBY_ACCOUNTING")
    control, queue = current()
    if row[2:4] == ["RUNNING", "0:0"]:
        require(exclusive_interruptible_holder(control, queue, step, label)
                and not (folder / "terminal.json").exists(), "ONLY_EXACT_STANDBY_IS_INTERRUPTIBLE")
        for index, pci in enumerate(worker["pci"]):
            card = json.loads(read(folder / f"card-{index}.json"))
            require(card["pci"] == pci and card["synthetic"] is card["active"] is True
                    and card["dtype"] == "BF16" and card["calls"] > 0
                    and -1 <= time.time() - card["epoch"] <= 25, "CURRENT_STANDBY_COMPUTE_WITNESS")
        save(audit / "term-intent.json", {"step": step, "accounting": row})
        signal = subprocess.run(["scancel", "--signal=TERM", step], capture_output=True, timeout=7)
        save(audit / "term-result.json", {"returncode": signal.returncode, "stderr_SHA256": sha256(signal.stderr).hexdigest()})
        require(signal.returncode == 0, "EXACT_STANDBY_TERM_FAILED")
    deadline = time.monotonic() + 85
    while time.monotonic() < deadline:
        [row] = accounting(step)
        control, queue = current()
        require(set(control) <= {step} and set(queue) <= {step}, "NODE_OWNERSHIP_CHANGED_DURING_HANDOFF")
        if (row[2:4] == ["COMPLETED", "0:0"] and row[8] not in ("", "Unknown")
                and not control and not queue and (folder / "terminal.json").is_file()):
            terminal = json.loads(read(folder / "terminal.json"))
            require(terminal["node"] == NODE and terminal["step"] == step and terminal["state"] == "WORKER_RETURNED",
                    "ACTUAL_STANDBY_WORKER_RETURN_REQUIRED")
            save(audit / "original-standby-terminal.json", {"accounting": row, "worker_terminal": terminal})
            return row
        time.sleep(1)
    raise ValueError("EXACT_STANDBY_RELEASE_NOT_VERIFIED")


def confirm_existing_release(claim, audit, label, folder):
    scope, step = claim["request"], claim["standby_step"]
    intent = json.loads(read(audit / "intent.json"))
    signal_intent = json.loads(read(audit / "term-intent.json"))
    signal_result = json.loads(read(audit / "term-result.json"))
    require(intent["request"] == scope and intent["standby_step"] == signal_intent["step"] == step
            and signal_intent["accounting"][:4] == [step, label, "RUNNING", "0:0"]
            and signal_result["returncode"] == 0
            and all(not (audit / x).exists() for x in
                    ("original-standby-terminal.json", "fresh-physical.json", "authority.json", "launch-receipt.json")),
            "ORIGINAL_TERM_ALREADY_SENT_AND_NO_TRAINING_AUTHORITY")
    [row] = accounting(step)
    terminal = json.loads(read(folder / "terminal.json"))
    require(row[:4] == [step, label, "COMPLETED", "0:0"] and row[5] == NODE
            and "gres/dcu=8" in row[6].split(",") and row[8] not in ("", "Unknown")
            and terminal["node"] == NODE and terminal["step"] == step
            and terminal["state"] == "WORKER_RETURNED" and current() == ({}, {}),
            "RECONCILED_ORIGINAL_STANDBY_RELEASE")
    save(audit / "original-standby-terminal.json", {"accounting": row, "worker_terminal": terminal})
    return row


PROBE = '''
import json, os, re, runpy, socket, sys
from pathlib import Path
source, port, request = sys.argv[1:]
step = os.environ["SLURM_STEP_ID"]
assert socket.gethostname().split(".")[0] == "f13r3n03" and os.environ["SLURM_JOB_ID"] == "1194900" and step.isdecimal()
assert os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
assert any(re.search(r"/job_1194900(?:[.]scope)?/step_"+step+r"(?:[.]scope)?/", line+"/")
           for line in Path("/proc/self/cgroup").read_text().splitlines())
sys.path.insert(0, str(Path(source).parent))
facts = runpy.run_path(source)["device_status"]([int(port)])
assert len(set(facts["PCIs"])) == 8 and facts["kfd_process_count"] == facts["own_device_fd_process_count"] == 0
assert facts["occupied_requested_ports"] == []
print(json.dumps(dict(request=request, step="1194900."+step, pci=sorted(facts["PCIs"]), port=int(port),
                      boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                      zero_KFD_and_same_UID_device_FD=True)), flush=True)
'''


def admission(claim, audit, pci):
    source = ROOT / claim["physical_probe_source"]
    read(source, claim["physical_probe_SHA256"])
    label = "sdxl-ratchet-released-" + claim["request"][:12]
    port = claim["rendezvous_port"]
    cmd = ["srun", "--exact", "--threads=1", "--immediate=5", "--jobid=" + PARENT,
           "--nodes=1", "--ntasks=1", "--nodelist=" + NODE, "--cpus-per-task=1", "--mem=1024M",
           "--time=00:00:40", "--gres=none", "--job-name=" + label, "--chdir=/",
           PYTHON, "-I", "-S", "-B", "-c", PROBE, str(source), str(port), claim["request"]]
    child = subprocess.run(cmd, capture_output=True, timeout=55)
    require(child.returncode == 0, "RELEASED_NODE_PHYSICAL_PROBE_FAILED")
    result = json.loads(child.stdout)
    require(result["request"] == claim["request"] and result["pci"] == pci
            and result["zero_KFD_and_same_UID_device_FD"] is True, "FRESH_MATCHED_EIGHT_PCI")
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        rows = accounting(result["step"])
        if len(rows) == 1 and rows[0][1:4] == [label, "COMPLETED", "0:0"]:
            require(rows[0][5] == NODE and "gres" not in rows[0][6], "EXACT_PHYSICAL_ZERO_GRES_ACCOUNTING")
            result["accounting"] = rows[0]
            return result, save(audit / "fresh-physical.json", result)
        time.sleep(0.5)
    raise ValueError("PHYSICAL_PROBE_TERMINAL_NOT_VERIFIED")


def handoff(claim, publication, stage_path, *, continue_after_signal=False):
    os.umask(0o077)
    scope = claim["request"]
    require(os.getuid() == 154459 and re.fullmatch("[0-9a-f]{32}", scope)
            and re.fullmatch("[0-9a-f]{32}", claim["standby_request"])
            and re.fullmatch("[0-9a-f]{40}", publication)
            and claim["parent"] == PARENT and claim["node"] == NODE
            and re.fullmatch(r"1194900[.]\d+", claim["standby_step"]), "PUBLISHED_SCOPE")
    stage = ROOT / stage_path
    label = "sdxl-ratchet-cp1to3-v3-" + scope[:12]
    require(stage == ROOT / "incoming" / (label + "-stage"), "EXACT_STAGED_SCOPE")
    read(stage / "stage.json", claim["stage_SHA256"])
    read(stage / "host.py", claim["staged_host_SHA256"])
    read(stage / "SOURCE_FILES.json", claim["manifest_SHA256"])
    require(not (ROOT / "results" / label).exists(), "UNSTARTED_TRAINING_SCOPE")
    probe = claim["runtime_step"]
    [cpu] = accounting(probe[0])
    require(cpu[:4] == probe[:4] and cpu[2:4] == ["COMPLETED", "0:0"] and cpu[5] == NODE
            and "gres" not in cpu[6], "EXACT_PRE_RELEASE_CPU_RUNTIME_PASS")
    read(ROOT / claim["physical_probe_source"], claim["physical_probe_SHA256"])
    old_label, holder, worker, pci = verify_holder(claim)
    audit = ROOT / "results" / (label + "-handoff")
    if continue_after_signal:
        released = confirm_existing_release(claim, audit, old_label, holder)
    else:
        audit.mkdir(mode=0o700)
        save(audit / "intent.json", {"request": scope, "publication": publication, "standby_step": claim["standby_step"]})
        released = release(claim, audit, old_label, holder, worker)
    physical, pin = admission(claim, audit, pci)
    require(current() == ({}, {}), "EXACT_EMPTY_TRAINING_NODE_BEFORE_START")
    epoch = time.time()
    authority = dict(request=scope, parent=PARENT, node=NODE, stage_SHA256=claim["stage_SHA256"],
                     epoch=epoch, deadline=epoch+2130, port=physical["port"], boot=physical["boot"], pci=physical["pci"],
                     root_GO=True, ordinary_excluded=True, fresh_physical_SHA256=pin)
    ticket = audit / "authority.json"
    auth_pin = save(ticket, authority)
    cmd = [PYTHON, "-I", "-S", "-B", str(stage / "host.py"), "start", "--request", scope,
           "--auth", str(ticket), "--auth-sha", auth_pin]
    with (audit / "controller.stdout.private").open("xb") as stdout, (audit / "controller.stderr.private").open("xb") as stderr:
        child = subprocess.Popen(cmd, cwd="/", stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, start_new_session=True)
    start = Path(f"/proc/{child.pid}/stat")
    ticks = int(start.read_text().rsplit(")", 1)[1].split()[19]) if start.exists() else None
    result = dict(request=scope, publication=publication, controller_PID=child.pid, controller_startticks=ticks,
                  fresh_physical_step=physical["step"], old_standby=released, epoch=epoch, deadline=authority["deadline"])
    save(audit / "launch-receipt.json", result)
    return result
