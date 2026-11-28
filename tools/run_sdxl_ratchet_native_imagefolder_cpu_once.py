"""Run and archive one native SDXL ImageFolder intake in the owned allocation."""
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
PARENT = "1194900"
NODE = "f13r4n03"
RUNTIME = ROOT / "results/training-t06-sdxl-runtime-v1"
IMAGE = ROOT / "containers/dtk26-sandbox-r1"
APP = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
COLS = "JobIDRaw,JobName%120,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End"
ENV = {**os.environ, "TZ": "UTC", "SLURM_TIME_FORMAT": "standard", "LC_ALL": "C"}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def query(*args):
    for delay in (0, 0.4, 0.8):
        if delay:
            time.sleep(delay)
        proc = subprocess.run(args, capture_output=True, env=ENV, text=True, timeout=12, check=True)
        if not proc.stderr and len(proc.stdout) < 2 << 20:
            return proc.stdout.splitlines()
    raise RuntimeError("Slurm returned an unclean read")


def archive(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, sort_keys=True, allow_nan=False)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())


def files(payload):
    claim = payload["claim"]
    needs = {
        "source/probe.py", "source/evidence/catalogue.json", "source/evidence/2766.json",
        "source/evidence/PLAN.json", "imagefolder/metadata.jsonl",
        *(f"imagefolder/view-{i:02d}-rgb.png" for i in range(3)),
    }
    need(set(claim["input_files"]) == set(payload["files"]) == needs, "Incorrect bound file set")
    decoded = {}
    for name in needs:
        pin = claim["input_files"][name]
        data = base64.b64decode(payload["files"][name], validate=True)
        need(0 < len(data) == pin["bytes"] <= 32768 and sha256(data).hexdigest() == pin["SHA256"],
             "Prepared member bytes differ")
        decoded[name] = data
    return decoded


def run(payload, transport):
    claim = payload["claim"]
    scope = claim["request"]
    need(re.fullmatch(r"[0-9a-f]{32}", scope) and
         (claim["parent"], claim["node"], claim["CPU"], claim["memory_MiB"], claim["DCU"]) ==
         (PARENT, NODE, 2, 4096, 0), "Incorrect fixed scope")
    need(not any(os.environ.get(k) for k in ("SLURM_OVERLAP", "SRUN_OVERLAP")), "Inherited Slurm overlap")
    decoded = files(payload)
    label = "sdxl-cc0-ratchet-native-imagefolder-" + scope[:12]
    result = ROOT / "results" / ("sdxl-cc0-ratchet-native-imagefolder-" + scope)
    started = time.time()
    epoch_cutoff = started + 120
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(started - 86400))

    def accounting():
        return [r for line in query("sacct", "-nP", "-S", since, "-j", PARENT, "-o", COLS)
                if len(r := line.split("|")) == 9 and r[1] == label]

    [parent] = query("scontrol", "show", "job", PARENT, "--oneliner")
    actual = dict(k.split("=", 1) for k in parent.split() if "=" in k)
    nodes = query("scontrol", "show", "hostnames", actual["NodeList"])
    need(actual["JobState"] == "RUNNING" and actual["UserId"].endswith(f"({os.getuid()})")
         and "gres/dcu=320" in actual["AllocTRES"].split(",") and len(set(nodes)) == len(nodes) == 40 and NODE in nodes,
         "Not the original owned allocation")
    need(RUNTIME.is_dir() and IMAGE.is_dir() and not os.path.lexists(result) and not accounting(),
         "Missing runtime or occupied request namespace")
    result.mkdir(mode=0o700)
    for name, data in decoded.items():
        p = result / name
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as output:
            output.write(data)
    archive(result / "intent.json", dict(scope=scope, request=transport, label=label, node=NODE, parent=PARENT,
        started=started, deadline=epoch_cutoff, dcus=0, gpu_training=False, approval_claim_SHA256=payload["claim_SHA256"]))

    command = [
        "srun", f"--jobid={PARENT}", f"--job-name={label}", "--exact", "--immediate=5",
        "--nodes=1", "--ntasks=1", f"--nodelist={NODE}", "--cpus-per-task=2", "--mem=4096M", "--gres=none",
        "--time=00:02:00", "--kill-on-bad-exit=1", APP, "exec", "--contain", "--no-home", "--pwd", "/",
        "--bind", f"{result}/source:/source:ro", "--bind", f"{result}/imagefolder:/ratchet-input:ro",
        "--bind", f"{RUNTIME}:/training-runtime:ro", "--bind", "/opt/hyhal:/opt/hyhal:ro", str(IMAGE),
        "/bin/bash", "--noprofile", "--norc", "-c",
        "set -euo pipefail; ulimit -c 0; source /opt/dtk/env.sh; "
        "export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "
        "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 "
        "ROCR_VISIBLE_DEVICES=-1 PYTHONPATH=/training-runtime/site; "
        "exec /usr/bin/timeout --kill-after=5s 80 python3 -B /source/probe.py native "
        f"--request {scope} --catalogue /source/evidence/catalogue.json --original-2766 /source/evidence/2766.json "
        "--holdout-plan /source/evidence/PLAN.json --input /ratchet-input",
    ]
    with (result / "stdout.private").open("xb") as out, (result / "stderr.private").open("xb") as err:
        try:
            child_rc = subprocess.run(command, stdout=out, stderr=err, env=ENV,
                                      timeout=max(1, epoch_cutoff-time.time())).returncode
        except subprocess.TimeoutExpired:
            child_rc = None
    rows = []
    for _ in range(10):
        rows = accounting()
        if len(rows) == 1 and rows[0][2] not in {"RUNNING", "COMPLETING", "PENDING"}:
            break
        time.sleep(0.6)
    raw = {}
    for name in ("stdout.private", "stderr.private"):
        with (result / name).open("rb") as stream:
            raw[name] = stream.read(32769)
        need(len(raw[name]) <= 32768, "Unbounded guest output")
    result_row = None
    if raw["stdout.private"]:
        try:
            result_row = json.loads(raw["stdout.private"])
        except (ValueError, UnicodeError):
            pass
    matched = (len(rows) == 1 and rows[0][2:4] == ["COMPLETED", "0:0"]
               and rows[0][5:7] == [NODE, "cpu=2,mem=4G,node=1"])
    passed = bool(matched and child_rc == 0 and isinstance(result_row, dict) and
                  result_row.get("request") == scope and result_row.get("step") == rows[0][0]
                  and result_row.get("native_imagefolder_rows") == 3 and result_row.get("passed") is True)
    response = dict(request=transport, scope=scope, accounting=rows, child_returncode=child_rc,
        guest_result=result_row, physical_device_measured=False, gpu_training_attempted=False, optimizer_updates=0,
        files={name: dict(bytes=len(b), SHA256=sha256(b).hexdigest()) for name, b in raw.items()}, passed=passed)
    if not passed:
        diagnostics = ("READ_ONLY_IMAGEFOLDER_MOUNT", "EXACT_NATIVE_IMAGEFOLDER_TRAIN_SCHEMA",
                       "EXACT_NATIVE_ROW_ORDER_FILE_AND_CAPTION", "EXACT_ZERO_GRES_SCOPE_AND_DEVICE_MASKS",
                       "EXACT_2766_NATIVE_DATASETS_RUNTIME_VERSION", "ModuleNotFoundError")
        response["known_diagnostics"] = [marker for marker in diagnostics if marker.encode() in raw["stderr.private"]]
    archive(result / "outcome.json", response)
    return response


if __name__ == "__main__":
    try:
        result = run(json.load(sys.stdin), REQUEST)
        print(json.dumps(dict(request=REQUEST, rc=0, response=result), sort_keys=True), flush=True)
    except Exception as error:
        frames = [(item.name, item.lineno) for item in traceback.extract_tb(error.__traceback__)][-4:]
        print(json.dumps(dict(request=REQUEST, rc=9, error_type=type(error).__name__, frames=frames,
                              error_SHA256=sha256(str(error).encode()).hexdigest()), sort_keys=True), flush=True)
