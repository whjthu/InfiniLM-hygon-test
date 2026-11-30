"""Submit at most one zero-card checkpoint loading check."""
from base64 import b64decode
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
NODE = "f13r1n14"
PARENT = "1103606"
COLUMNS = "JobIDRaw,JobName%100,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def write(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def encoded(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def query(*args):
    return subprocess.check_output(args, text=True, timeout=8, env=dict(os.environ, TZ="UTC", LC_ALL="C"))


def current_job(label):
    line = query("scontrol", "show", "job", PARENT, "--oneliner")
    j = dict(x.split("=", 1) for x in line.split() if "=" in x)
    need(j.get("JobId") == PARENT and j.get("JobState") == "RUNNING" and j.get("UserId", "").endswith("(154459)")
         and NODE in query("scontrol", "show", "hostnames", j["NodeList"]).splitlines(), "EXACT_ACTIVE_PARENT_AND_NODE")
    seen = query("sacct", "-nP", "-j", PARENT, "-S", "now-1day", "-o", COLUMNS)
    need(not any(row.split("|")[1:2] == [label] for row in seen.splitlines()), "SCOPE_ALREADY_EXECUTED")


def run(request, packet):
    need(os.getuid() == 154459 and re.fullmatch("[a-f0-9]{32}", request), "EXACT_TARGET_AND_REQUEST")
    need(set(packet) == {"worker", "worker_SHA256", "publication"} and
         re.fullmatch("[0-9a-f]{40}", packet["publication"]), "EXACT_PUBLISHED_PACKET")
    raw = b64decode(packet["worker"], validate=True)
    need(0 < len(raw) <= 32768 and sha256(raw).hexdigest() == packet["worker_SHA256"], "PINNED_WORKER_BYTES")
    label = "hymotion-official-base-load-" + request[:12]
    current_job(label)
    stage = ROOT / "results" / ("hymotion-official-base-load-" + request)
    stage.mkdir(mode=0o700)
    write(stage / "checkpoint.py", raw)
    args = ["srun", "--threads=1", "--jobid=" + PARENT, "--job-name=" + label,
            "--exact", "--immediate=5", "-N1", "-n1", "--nodelist=" + NODE,
            "--cpus-per-task=4", "--mem=16384M", "--gres=none", "--time=00:03:00", "--kill-on-bad-exit=1",
            "/public/software/apps/apptainer/1.3.4/bin/apptainer", "exec", "--contain", "--no-home", "--pwd", "/"]
    mounts = (
        (stage, "/check"),
        (ROOT / "results/training-hymotion-target-meta-CPU-v2/source", "/qualified"),
        (ROOT / "candidates/training-hymotion-official-base-v1/HY-Motion-1.0", "/weights"),
        (ROOT / "results/training-t06-sdxl-runtime-v1", "/training-runtime"),
        (Path("/opt/hyhal"), "/opt/hyhal"),
    )
    for host, guest in mounts:
        need(host.is_dir(), "REQUIRED_ORIGINAL_BIND_MISSING")
        args.extend(("--bind", f"{host}:{guest}:ro"))
    shell = """set -euo pipefail
umask 077
ulimit -c 0
source /opt/dtk/env.sh
export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/training-runtime/site
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
exec /usr/bin/python3 -B /check/checkpoint.py "$1"
"""
    args += [str(ROOT / "containers/dtk26-sandbox-r1"), "/bin/bash", "--noprofile", "--norc", "-c",
             shell, "hymotion-loader", request]
    current_job(label)
    write(stage / "intent.json", encoded(dict(request=request, label=label, epoch=time.time(), node=NODE,
          parent=PARENT, CPU=4, memory_MiB=16384, GPU=0, slurm_seconds=180, worker_SHA256=packet["worker_SHA256"],
          publication=packet["publication"], argv_SHA256=sha256(encoded(args)).hexdigest())))
    out = subprocess.run(args, capture_output=True, timeout=190)
    write(stage / "stdout.private", out.stdout)
    write(stage / "stderr.private", out.stderr)
    worker = None
    try:
        worker = json.loads(out.stdout.decode().strip().splitlines()[-1])
        need(worker["request"] == request, "SCOPE_WORKER_RESPONSE_MISMATCH")
    except (UnicodeError, IndexError, KeyError):
        pass
    result = dict(request=request, label=label, rc=out.returncode, worker=worker,
                  stdout_SHA256=sha256(out.stdout).hexdigest(), stderr_SHA256=sha256(out.stderr).hexdigest())
    write(stage / "result.json", encoded(result))
    return result


if __name__ == "__main__":
    os.umask(0o077)
    print(json.dumps(run(REQUEST, json.load(sys.stdin)), sort_keys=True), flush=True)
