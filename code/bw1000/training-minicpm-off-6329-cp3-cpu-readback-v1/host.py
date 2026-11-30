"""One scoped zero-GRES MiniCPM readback on a freshly empty authorized node."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

sys.path.insert(0, str(Path(__file__).resolve().parent))

from contract import ARCHIVE_SHA, HEX, NEW, ORIGINAL_NODE, PARENT, R, RUN, SCOPE, doc, historical, inspect, need, pinned, wire


HERE = Path(__file__).resolve().parent
COLUMNS = "JobIDRaw,JobName%100,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End"
NODE = re.compile(r"f\d{2}r\d+n\d{2}")
STEP = re.compile(PARENT + r"\.[0-9]+")
MINI_IMAGE = R / "containers/dtk26-sandbox-r1"
RUNTIME = R / "results/training-vlm-swift-offline-runtime-v1"
APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
UID = 154459
AUTHORIZED_NODE = "f13r1n05"


def query(*argv):
    result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, timeout=10, check=True,
                            env={**os.environ, "TZ": "UTC", "SLURM_TIME_FORMAT": "standard", "LC_ALL": "C"})
    need(len(result.stdout) <= 2 << 20, "BOUNDED_ORIGINAL_SCHEDULER_RESPONSE")
    return result.stdout.decode().splitlines()


def acct(q, job):
    since = "2026-11-30T00:00:00"
    rows = [line.split("|") for line in q("sacct", "-j", job, "-S", since, "-nP", "-o", COLUMNS)]
    need(all(len(row) == 9 for row in rows), "EXACT_UTC_9_COLUMN_ACCOUNTING")
    return rows


def fields(line):
    return dict(re.findall(r"(?:^|\s)([A-Za-z][A-Za-z0-9_/]+)=(\S+)", line))


def contains(q, node, value):
    if NODE.fullmatch(value):
        return node == value
    need(value not in {"", "Unknown", "(null)", "None assigned"}, "EXACT_SCHEDULER_NODE_EXPRESSION")
    members = q("scontrol", "show", "hostnames", value)
    need(bool(members) and all(NODE.fullmatch(item) for item in members), "EXACT_SCHEDULER_EXPANDED_NODES")
    return node in members


def verify_history(q, archive):
    # The source archive is pinned and preserved in Asia/Shanghai display time.
    archive_zone = timezone(timedelta(hours=8))
    for role in ("gpu", "post"):
        row = archive["actual_" + role]
        utc_row = [*row[:7], *(
            datetime.fromisoformat(value).replace(tzinfo=archive_zone).astimezone(timezone.utc)
            .strftime("%Y-%m-%dT%H:%M:%S") for value in row[7:]
        )]
        need([item for item in acct(q, row[0]) if item[0] == row[0]] == [utc_row],
             "EXACT_LIVE_READ_OF_FAILED_GPU_AND_CLEAN_POST")


def claim_gate(claim, request, manifest_sha, now):
    need(set(claim) == {"request", "parent", "node", "authorized_node", "issued_epoch", "inventory_SHA256",
                        "source_manifest_SHA256", "CPU", "memory_MiB", "DCU", "GPU_GO", "training_GO"}
         and claim["request"] == request and NEW.fullmatch(request) and request != SCOPE
         and claim["parent"] == PARENT and claim["node"] == AUTHORIZED_NODE
         and claim["authorized_node"] is True and claim["GPU_GO"] is claim["training_GO"] is False
         and (claim["CPU"], claim["memory_MiB"], claim["DCU"]) == (4, 8192, 0)
         and claim["source_manifest_SHA256"] == manifest_sha and HEX.fullmatch(claim["inventory_SHA256"])
         and type(claim["issued_epoch"]) in (int, float) and 0 <= now - claim["issued_epoch"] <= 65,
         "EXACT_FRESH_IDLE_ALTERNATE_ZERO_GRES_AUTHORITY")


def site(q, node, label):
    record, = map(fields, q("scontrol", "show", "job", PARENT, "--oneliner"))
    reserved, = q("squeue", "-h", "-j", PARENT, "-o", "%i|%T|%N")
    job, status, nodes = reserved.split("|")
    end_time = datetime.fromisoformat(record["EndTime"]).replace(tzinfo=timezone.utc).timestamp()
    need(node == AUTHORIZED_NODE and node != ORIGINAL_NODE and end_time >= time.time() + 195
         and record["JobId"] == job == PARENT and record["JobState"] == status == "RUNNING"
         and record["UserId"].endswith(f"({UID})") and contains(q, node, record["NodeList"]) and contains(q, node, nodes),
         "EXACT_PROJECT_PARENT_AND_IDLE_ALTERNATE_NODE_MEMBERSHIP")
    for line in q("scontrol", "show", "step", PARENT, "--oneliner"):
        row = fields(line)
        step = row["StepId"]
        if step in (PARENT + ".batch", PARENT + ".extern"):
            continue
        need(STEP.fullmatch(step) and not contains(q, node, row["NodeList"]), "OTHER_NODE_CONTROLLER_NUMBERED_STEP")
    for line in q("squeue", "--steps", "-h", "-j", PARENT, "-o", "%i|%j|%N"):
        step, name, nodes = line.split("|")
        if step in (PARENT + ".batch", PARENT + ".extern"):
            continue
        need(STEP.fullmatch(step) and name != label and not contains(q, node, nodes), "OTHER_NODE_OR_REPLAY_QUEUE_STEP")
    for row in acct(q, PARENT):
        if not STEP.fullmatch(row[0]):
            continue
        need(row[1] != label, "NO_REPLAY_ON_ANY_NODE")
        if row[2] not in {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED"}:
            need(not contains(q, node, row[5]), "OTHER_NODE_LIVE_ACCOUNTING")


def sources(source_sha):
    entries = doc(HERE / "SOURCE_FILES.json", source_sha, 16384)
    need(set(entries) == {"host.py", "reader.py", "contract.py", "test_local.py", "HANDOFF.md"}, "EXACT_SOURCE_MANIFEST")
    return {name: pinned(HERE / name, 64 << 10, stamp, keep=True)[1] for name, stamp in entries.items()}


def put(path, body):
    with path.open("xb") as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())


def extract_result(raw):
    marker = b"MINICPM_6329_CP3_CPU "
    lines = raw.splitlines()
    need(len(raw) <= 64 << 10 and sum(line.startswith(marker) for line in lines) == 1
         and lines[-1].startswith(marker), "EXACT_ONE_BOUNDED_FINAL_CPU_RESULT_MARKER")
    prefix = b"\n".join(lines[:-1])
    return json.loads(lines[-1][len(marker):]), dict(line_count=len(lines) - 1, SHA256=sha256(prefix).hexdigest())


def command(root, request, node, label, inventory_sha):
    args = ["python3", "-B", str(root / "reader.py"), "--run", str(RUN), "--archive", str(root / "archive.json"),
            "--inventory", str(root / "inventory.json"), "--inventory-sha", inventory_sha,
            "--node", node, "--request", request]
    bind = [(RUN, RUN), (root, root), (RUNTIME, "/swift-runtime")]
    slurm = ["srun", "--exact", "--threads=1", "--immediate=8", "--chdir=/", "--jobid=" + PARENT,
             "--job-name=" + label, "--nodes=1", "--ntasks=1", "--nodelist=" + node, "--cpus-per-task=4",
             "--mem=8192M", "--gres=none", "--time=00:03:00", "--kill-on-bad-exit=1", APPTAINER, "exec", "--contain", "--no-home"]
    for source, target in bind:
        slurm += ["--bind", f"{source.as_posix()}:{target}:ro"]
    return [*slurm, str(MINI_IMAGE), "/bin/bash", "-c", "source /opt/dtk/env.sh >&2 && "
            "export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 "
            "HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 "
            f"PYTHONPATH={shlex.quote(str(RUN / 'src') + ':/swift-runtime/site')} && exec {shlex.join(args)}"]


def start(args, archive, inventory):
    need(os.geteuid() == UID and not os.environ.get("SLURM_STEP_ID"), "EXACT_PROJECT_LOGIN_HOST")
    installed = sources(args.source_manifest_sha)
    grant = doc(args.claim, args.claim_sha, 16384)
    raw = wire(inventory)
    pin = sha256(raw).hexdigest()
    node = grant["node"]
    label = "minicpm-6329-cp3-read-" + args.request[:12]
    need(pin == grant["inventory_SHA256"], "EXACT_FRESH_INSPECTED_ORIGINAL_CP3_BYTES")
    claim_gate(grant, args.request, args.source_manifest_sha, time.time())
    verify_history(query, archive)
    site(query, node, label)
    claim_gate(grant, args.request, args.source_manifest_sha, time.time())
    root = R / "results" / ("minicpm-6329-cp3-cpu-" + args.request)
    root.mkdir(mode=0o700)
    for name in ("reader.py", "contract.py"):
        put(root / name, installed[name])
    put(root / "archive.json", pinned(args.archive, 1 << 20, ARCHIVE_SHA, keep=True)[1])
    put(root / "inventory.json", raw)
    argv = command(root, args.request, node, label, pin)
    put(root / "intent.json", wire(dict(request=args.request, label=label, node=node, parent=PARENT, gpu_attempted=False,
         claim_SHA256=args.claim_sha, inventory_SHA256=pin, argv_SHA256=sha256(wire(argv)).hexdigest())))
    result = dict(request=args.request, node=node, label=label, actual_DCU=0, training_started=False, passed=False)
    try:
        with (root / "stdout.log").open("xb") as stdout, (root / "stderr.log").open("xb") as stderr:
            child = subprocess.run(argv, cwd="/", stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, timeout=185)
        result["srun_rc"] = child.returncode
        need(child.returncode == 0, "ORIGINAL_CPU_READER_CHILD_FAILED")
        _, stdout = pinned(root / "stdout.log", 64 << 10, keep=True)
        verdict, prefix = extract_result(stdout)
        step = verdict["actual_step"]
        need(STEP.fullmatch(step) and verdict["request"] == args.request and verdict["inventory_SHA256"] == pin
             and verdict["CP3_verified_files"] == 17 and verdict["rank_training_state_matches"] == 8
             and verdict["actual_DCU"] == 0 and verdict["passed"] is True, "EXACT_BOUNDED_CPU_READER_RESULT")
        rows = []
        for delay in (0, 1, 2, 4):
            time.sleep(delay)
            rows = [row for row in acct(query, step) if row[0] == step]
            if len(rows) == 1 and rows[0][2] not in ("RUNNING", "PENDING", "COMPLETING"):
                break
        row, = rows
        need(row[1:4] == [label, "COMPLETED", "0:0"] and row[5] == node
             and set(row[6].split(",")) in ({"cpu=4", "mem=8G", "node=1"}, {"cpu=4", "mem=8192M", "node=1"})
             and row[7] <= row[8], "INDEPENDENT_EXACT_ZERO_GRES_CPU_TERMINAL")
        result.update(passed=True, reader=verdict, accounting=row, stdout_prefix=prefix)
    except Exception as error:
        result.update(error_type=type(error).__name__, error_SHA256=sha256(str(error).encode()).hexdigest())
    put(root / "terminal.json", wire(result))
    return result


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for name in ("inspect", "start"):
        action = sub.add_parser(name)
        action.add_argument("--archive", type=Path, required=True)
        if name == "start":
            action.add_argument("--claim", type=Path, required=True)
            for key in ("request", "claim-sha", "source-manifest-sha"):
                action.add_argument("--" + key, required=True)
    args = p.parse_args()
    archive = historical(args.archive)
    inventory = inspect(archive)
    summary = (dict(source_only=True, inventory_SHA256=sha256(wire(inventory)).hexdigest(),
                    checkpoint_members=17, original_producer_inventory=inventory["original_producer_inventory"],
                    original_scope=SCOPE, no_new_step=True) if args.mode == "inspect" else start(args, archive, inventory))
    print(json.dumps(summary, sort_keys=True), flush=True)
