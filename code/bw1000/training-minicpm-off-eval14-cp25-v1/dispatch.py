"""Own one preflight, one held-out generation step and a confirmed terminal postflight."""

from base64 import b64decode
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


PROJECT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
PARENT, NODE = "1103606", "f13r1n19"
PYTHON = "/usr/local/python3.12/bin/python3"
SNAPSHOT = PROJECT / "results/training-minicpm-off-order2-miopen-5be85fdaad2d/target-worker/snapshot.py"
SNAPSHOT_SHA = "be40cbf5d125be73362cab83c718169a974f8f3d9f02c977f65fc97ea0088134"
COLS = "JobIDRaw,JobName%120,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End"
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"}


def need(ok, error):
    if not ok:
        raise ValueError(error)


def wire(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def put(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def bounded(path, cap=1 << 18):
    with path.open("rb") as stream:
        raw = stream.read(cap + 1)
    need(0 < len(raw) <= cap, "Evaluation metadata size differs")
    return raw


def run(*argv):
    return subprocess.check_output(argv, text=True, timeout=10, env={**os.environ, "TZ": "UTC"}).splitlines()


def accounting(label):
    return [row for line in run("sacct", "-j", PARENT, "-nP", "-o", COLS)
            if len(row := line.split("|")) == 9 and row[1] == label]


def terminal_row(label):
    for delay in (0, 0.4, 1, 2):
        time.sleep(delay)
        rows = accounting(label)
        if len(rows) == 1 and rows[0][2] in TERMINAL and rows[0][8] not in ("", "Unknown"):
            return rows[0]
    raise ValueError("Exact original Slurm terminal step is not confirmed")


def snapshot(ticket, label, phase):
    sublabel = label + "-root" + phase
    need(not accounting(sublabel) and digest(bounded(SNAPSHOT)) == SNAPSHOT_SHA, "Snapshot scope changed")
    payload = ("import json,sys\nfrom pathlib import Path\nfrom hashlib import sha256\n"
               f"src=Path({str(SNAPSHOT)!r}).read_bytes()\nassert sha256(src).hexdigest()=={SNAPSHOT_SHA!r}\n"
               "ns={'__name__':'frozen_snapshot'}\nexec(compile(src,'snapshot.py','exec'),ns)\n"
               "print(json.dumps(ns['snapshot'](False),sort_keys=True))\n")
    cmd = ["srun", "--threads=1", "--jobid=" + PARENT, "--job-name=" + sublabel, "--exact", "--immediate=5",
           "--nodes=1", "--ntasks=1", "--nodelist=" + NODE, "--cpus-per-task=2", "--mem=2048M",
           "--gres=none", "--time=00:01:00", PYTHON, "-B", "-c", payload]
    with (ticket / (phase + ".log")).open("xb") as out, (ticket / (phase + ".err")).open("xb") as err:
        result = subprocess.run(cmd, stdout=out, stderr=err, stdin=subprocess.DEVNULL, timeout=67)
    need(result.returncode == 0, "CPU physical snapshot failed")
    observed = json.loads(bounded(ticket / (phase + ".log")))
    row = terminal_row(sublabel)
    need(row[0] == observed["step"] and row[2:4] == ["COMPLETED", "0:0"] and row[5] == observed["node"] == NODE
         and set(row[6].split(",")) == {"cpu=2", "mem=2G", "node=1"}
         and observed["full_fd_inventory_performed"] is True and observed["kfd_holder_count"] == 0
         and len(observed["pci"]) == len(set(observed["pci"])) == 8, "Physical snapshot or accounting differs")
    put(ticket / (phase + ".json"), wire(dict(actual=observed, accounting=row)))
    return observed, row[0]


def drive(ticket, claim):
    req = claim["request"]
    label = "training-minicpm-off-eval14-cp25-" + req[:12]
    install = PROJECT / "incoming" / label
    sys.path.insert(0, str(install))
    import host

    state = dict(request=req, pre_step=None, gpu_step=None, post_step=None, passed=False, no_gold=True)
    try:
        host.checked_stage(req, claim["stage_SHA256"])
        host.parent_clear(PARENT, NODE)
        before, state["pre_step"] = snapshot(ticket, label, "pre")
        host.parent_clear(PARENT, NODE)
        need(not accounting(label), "Original evaluation accounting already exists")
        now = time.time()
        grant = dict(request=req, parent=PARENT, node=NODE, stage_SHA256=claim["stage_SHA256"], root_GO=True,
                     ordinary_excluded=True, physical_clean=True, prior_holder_reconciled=True,
                     observed_epoch=now, expires_epoch=now + 60, boot=before["boot_id"], pci=before["pci"])
        grant_bytes = wire(grant)
        put(ticket / "grant.json", grant_bytes)
        command = [PYTHON, "-B", str(install / "host.py"), "start", "--request", req, "--parent", PARENT,
                   "--node", NODE, "--stage-sha", claim["stage_SHA256"], "--grant", str(ticket / "grant.json"),
                   "--grant-sha", digest(grant_bytes)]
        with (ticket / "start.log").open("xb") as out, (ticket / "start.err").open("xb") as err:
            result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=950)
        state["launcher_rc"] = result.returncode
        state["gpu_step"] = terminal_row(label)[0]
        after, state["post_step"] = snapshot(ticket, label, "post")
        need((before["boot_id"], before["pci"]) == (after["boot_id"], after["pci"]), "Postflight devices differ")
        state["post_clean"] = True
        seal = host.terminal(req, PARENT)
        state["terminal"] = seal
        state["passed"] = result.returncode == 0 and seal["passed"] is True
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        state.update(error_type=type(error).__name__, error_SHA256=digest(str(error).encode()))
    put(ticket / "outcome.json", wire(state))


def start(payload, request, claim_sha, publication):
    raw = b64decode(payload["claim"], validate=True)
    source = b64decode(payload["source"], validate=True)
    claim = json.loads(raw)
    need(os.getuid() == 154459 and re.fullmatch(r"[0-9a-f]{40}", publication)
         and digest(raw) == claim_sha and digest(source) == claim["launcher_SHA256"]
         and claim["transport"] == request != claim["request"] and claim["parent"] == PARENT and claim["node"] == NODE
         and claim["GPU_GO"] is True and claim["gold_access"] is False and claim["prediction_egress"] is False,
         "Frozen generation-only authority differs")
    for name in ("user_hold", "infiniops_hold", "ordinary_roster"):
        body = b64decode(payload[name], validate=True)
        need(digest(body) == claim[name + "_SHA256"], "Handover or ordinary roster differs")
        entry = json.loads(body)
        nodes = entry["nodes"] if name != "ordinary_roster" else [row["predecessor"]["node"] for row in entry["policies"]]
        need(NODE not in nodes, "Evaluation placement is reserved in another scope")
    label = "training-minicpm-off-eval14-cp25-" + claim["request"][:12]
    install = PROJECT / "incoming" / label
    stage = bounded(install / "STAGE.json")
    need(digest(stage) == claim["stage_SHA256"] and json.loads(stage)["gold_read"] is False,
         "Target evaluation source stage changed")
    need(not (PROJECT / "results" / label).exists(), "Existing evaluation namespace")
    ticket = PROJECT / "incoming" / ("minicpm-cp25-eval-owner-" + claim["request"])
    ticket.mkdir(mode=0o700)
    put(ticket / "intent.json", wire(dict(request=request, claim_SHA256=claim_sha, publication=publication)))
    put(ticket / "claim.json", raw)
    put(ticket / "owner.py", source)
    with (ticket / "owner.log").open("xb") as out, (ticket / "owner.err").open("xb") as err:
        process = subprocess.Popen([PYTHON, "-B", str(ticket / "owner.py"), "--drive", str(ticket)],
                                   stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True)
    stat = (Path("/proc") / str(process.pid) / "stat").read_text().rsplit(")", 1)[1].split()
    result = dict(request=request, evaluation=claim["request"], pid=process.pid, startticks=int(stat[19]),
                  host_boot_SHA256=digest(Path("/proc/sys/kernel/random/boot_id").read_bytes()), owner_started=True)
    put(ticket / "launch.json", wire(result))
    return result


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--drive":
        root = Path(sys.argv[2])
        drive(root, json.loads(bounded(root / "claim.json")))
    else:
        data = sys.stdin.buffer.read((1 << 19) + 1)
        need(0 < len(data) <= 1 << 19, "Evaluation launch packet extent")
        print(wire(start(json.loads(data), *BINDING)).decode(), end="", flush=True)
