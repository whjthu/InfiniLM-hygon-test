"""Launch the published VizWiz provider check once in its original zero-card topology."""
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
RESULTS = ROOT / "results"
PARENT, NODE = "1103606", "f13r1n15"
V3 = "655b34b9343e7904b62e248d41ce823c28ed7b49b8641272688072edc8081228"
WORKER = "9f1abe67e4e0ee1431848e50e544ba23cf88e7411bb3cb8ad800cea6c04ee1e5"
PROCESSOR = RESULTS / "training-gemma-processor-assets-v1/models/gemma-3-4b-it"
COLUMNS = "JobIDRaw,JobName%100,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End"


def need(ok, code):
    if not ok:
        raise ValueError(code)


def checked_bytes(value, expected, limit=128 << 10):
    data = b64decode(value, validate=True)
    need(0 < len(data) <= limit and sha256(data).hexdigest() == expected, "FROZEN_SOURCE_MISMATCH")
    return data


def once(path, data):
    with path.open("xb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())


def encode(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def scheduler(*args):
    return subprocess.check_output(args, text=True, timeout=7, env=dict(os.environ, TZ="UTC", LC_ALL="C"))


def rows(label):
    raw = scheduler("sacct", "-nP", "-j", PARENT, "-S", "now-1day", "-o", COLUMNS)
    exact = [row.split("|") for row in raw.splitlines() if len(row.split("|")) == 9 and row.split("|")[1] == label]
    need(len(exact) <= 1, "MULTIPLE_EXACT_ACCOUNTING_ROWS")
    return exact


def validate_parent(label):
    job = dict(field.split("=", 1) for field in
               scheduler("scontrol", "show", "job", PARENT, "--oneliner").split() if "=" in field)
    need(job.get("JobId") == PARENT and job.get("JobState") == "RUNNING" and
         job.get("UserId", "").endswith("(154459)") and
         NODE in scheduler("scontrol", "show", "hostnames", job["NodeList"]).splitlines(),
         "EXACT_CURRENT_PARENT_AND_NODE")
    active = scheduler("squeue", "--steps", "-h", "-j", PARENT, "-o", "%i|%j")
    need(not any(row.split("|")[-1] == label for row in active.splitlines()) and not rows(label),
         "EXACT_REQUEST_ALREADY_EXISTS")


def command(run, label, request):
    args = ["srun", "--threads=1", "--jobid=" + PARENT, "--job-name=" + label, "--exact", "--immediate=5",
            "-N1", "-n1", "--nodelist=" + NODE, "--cpus-per-task=2", "--mem=8192M", "--gres=none",
            "--time=00:02:00", "--kill-on-bad-exit=1", "/public/software/apps/apptainer/1.3.4/bin/apptainer",
            "exec", "--contain", "--no-home", "--pwd", "/"]
    binds = ((run / "v3", "/vizwiz-arrow-source"), (run / "provider", "/provider-check"),
             (PROCESSOR, str(PROCESSOR)), (RESULTS / "training-vlm-swift-offline-runtime-v1", "/swift-runtime"),
             (RESULTS / "training-minicpm-hygon-processor-r2/cpu/runtime-site", "/minicpm-transformers"),
             (Path("/usr/local/hyhal"), "/opt/hyhal"))
    for source, guest in binds:
        need(source.is_dir() and source.resolve(strict=True) == source, "REQUIRED_BIND_MISSING_OR_ALIASED")
        args += ["--bind", f"{source}:{guest}:ro"]
    shell = """set -euo pipefail
umask 077
ulimit -c 0
source /opt/dtk/env.sh
export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/minicpm-transformers:/swift-runtime/site
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
scratch=$(mktemp -d /tmp/vw4-XXXXXXXX)
exec /usr/bin/python3 -B /provider-check/verify_provider.py --source /vizwiz-arrow-source --request "$1" --scratch "$scratch"
"""
    return [*args, str(ROOT / "containers/dtk26-sandbox-r1"), "/bin/bash", "--noprofile", "--norc",
            "-c", shell, "vizwiz-provider", request]


def execute(request, payload):
    need(os.getuid() == 154459 and re.fullmatch("[0-9a-f]{32}", request), "EXACT_HOST_AND_REQUEST")
    need(set(payload) == {"publication", "sources"} and re.fullmatch("[0-9a-f]{40}", payload["publication"]),
         "EXACT_PUBLISHED_SCOPE")
    package = payload["sources"]
    raw = checked_bytes(package["SOURCE_FILES.json"], V3, 16384)
    manifest = json.loads(raw)["files"]
    original = {"MODEL_PROCESSOR_FILES.json", "continuous-plan.json", "lineage.py", "native_route.py",
                "probe.py", "sampler_v6.py"}
    need(set(manifest) == original and set(package) == original | {"verify_provider.py", "SOURCE_FILES.json"},
         "EXACT_PACKAGE_MEMBERS")
    contents = {name: checked_bytes(package[name], pin["SHA256"]) for name, pin in manifest.items()}
    need(all(len(contents[name]) == pin["bytes"] for name, pin in manifest.items()), "EXACT_V3_LENGTH")
    worker = checked_bytes(package["verify_provider.py"], WORKER)
    run = RESULTS / ("vizwiz-provider-v4-" + request)
    label = "vizwiz-provider-v4-" + request[:12]
    validate_parent(label)
    run.mkdir(mode=0o700)
    for folder in ("v3", "provider"):
        (run / folder).mkdir(mode=0o700)
    for name, data in {**contents, "SOURCE_FILES.json": raw}.items():
        once(run / "v3" / name, data)
    once(run / "provider/verify_provider.py", worker)
    argv = command(run, label, request)
    validate_parent(label)
    once(run / "intent.json", encode(dict(request=request, label=label, epoch=time.time(), parent=PARENT,
         node=NODE, CPU=2, memory_MiB=8192, GPU=0, slurm_seconds=120, publication=payload["publication"],
         worker_SHA256=WORKER, v3_manifest_SHA256=V3, argv_SHA256=sha256(encode(argv)).hexdigest())))
    # The exact intent stays authoritative if the caller loses the response.
    run_result = subprocess.run(argv, capture_output=True, timeout=130)
    once(run / "stdout.private", run_result.stdout)
    once(run / "stderr.private", run_result.stderr)
    try:
        worker_result = json.loads(run_result.stdout.decode().strip().splitlines()[-1])
    except (UnicodeError, IndexError, ValueError):
        worker_result = {}
    allowed = {"request", "step", "passed", "phase", "loaded", "training_args_MRO", "parsed", "sampler", "failure",
               "model_loads", "GPU", "arrow_loads", "optimizer_updates", "original_training_view_opened"}
    result = {key: value for key, value in worker_result.items() if key in allowed}
    need(not result or result.get("request") == request, "MISMATCHED_PROVIDER_WORKER_RESPONSE")
    response = dict(request=request, label=label, rc=run_result.returncode, worker=result,
                    stdout_SHA256=sha256(run_result.stdout).hexdigest(),
                    stderr_SHA256=sha256(run_result.stderr).hexdigest(), stderr_bytes=len(run_result.stderr))
    once(run / "result.json", encode(response))
    return response


if __name__ == "__main__":
    print(json.dumps(execute(REQUEST, json.load(sys.stdin)), sort_keys=True), flush=True)
