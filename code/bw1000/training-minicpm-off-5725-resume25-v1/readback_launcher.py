"""Run one read-only, zero-DCU load of the completed MiniCPM checkpoints."""

from base64 import b64decode
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time


PROJECT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
PYTHON = "/usr/local/python3.12/bin/python3"
APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
PARENT, NODE = "1103606", "f13r1n19"
COLS = "JobIDRaw,JobName%100,State,ExitCode,ElapsedRaw,NodeList,AllocTRES"


def digest(raw):
    return sha256(raw).hexdigest()


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def exact(path, expected):
    with path.open("rb") as stream:
        raw = stream.read(262145)
    check(0 < len(raw) <= 262144 and digest(raw) == expected, "Independent readback source changed")
    return json.loads(raw)


def put(path, body):
    with path.open("xb") as stream:
        stream.write(body if isinstance(body, bytes) else (json.dumps(body, sort_keys=True) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())


def query(*argv):
    env = {**os.environ, "LC_ALL": "C", "TZ": "UTC"}
    result = subprocess.run(argv, check=True, capture_output=True, env=env, timeout=10)
    check(len(result.stdout) <= 1 << 20, "Oversized Slurm response")
    return result.stdout.decode().splitlines()


def accounting(step):
    return [row for line in query("sacct", "-nP", "-j", step, "-o", COLS)
            if len(row := line.split("|")) == 7 and row[0] == step]


def execute(body, request, expected_claim):
    raw = b64decode(body["claim"], validate=True)
    reader = b64decode(body["reader"], validate=True)
    check(digest(raw) == expected_claim, "Independent CPU claim differs")
    claim = json.loads(raw)
    check((claim["transport"], claim["parent"], claim["node"], claim["DCU"]) == (request, PARENT, NODE, 0)
          and claim["GPU_GO"] is False and claim["training_GO"] is False
          and os.getuid() == 154459 and digest(reader) == claim["reader_SHA256"], "Wrong CPU-only authority")
    scope = claim["scope"]
    check(re.fullmatch("[0-9a-f]{32}", scope), "Invalid original resume scope")
    run = PROJECT / "results" / ("training-minicpm-off-order2-miopen-" + scope[:12])
    original = exact(run / "training-outcome.json", claim["owner_outcome_SHA256"])
    check(original["completed"] is original["clean_post"] is True and original["request"] == scope,
          "Original resume has no clean terminal outcome")
    for phase in ("gpu", "post"):
        step = claim[phase + "_step"]
        rows = accounting(step)
        check(original["phases"][phase]["row"][0] == step and len(rows) == 1
              and rows[0][2:4] == ["COMPLETED", "0:0"] and rows[0][5] == NODE,
              "Original Slurm phase did not pass")
    for checkpoint_step, expected in claim["inventory_SHA256"].items():
        exact(run / f"resumed-checkpoint-{checkpoint_step}-files.json", expected)
    [line] = query("scontrol", "show", "job", PARENT, "-o")
    job = dict(part.split("=", 1) for part in line.split() if "=" in part)
    check(job["JobId"] == PARENT and job["JobState"] == "RUNNING"
          and job["UserId"].endswith(f"({os.getuid()})")
          and NODE in query("scontrol", "show", "hostnames", job["NodeList"]), "CPU node allocation differs")
    for line in query("scontrol", "show", "step", PARENT, "-o"):
        row = dict(part.split("=", 1) for part in line.split() if "=" in part)
        if not re.fullmatch(PARENT + r"\.[0-9]+", row["StepId"]):
            continue
        members = row["NodeList"]
        check(members != NODE and (re.fullmatch(r"f\d+r\d+n\d+", members)
                                  or NODE not in query("scontrol", "show", "hostnames", members)),
              "CPU audit node already has a numbered step")

    root = PROJECT / "results" / ("minicpm-resume25-checkpoint-readback-" + request)
    root.mkdir(mode=0o700)
    put(root / "intent.json", dict(request=request, claim_SHA256=expected_claim, source_scope=scope, DCU=0))
    script = root / "reload_resume.py"
    put(script, reader)
    label = "minicpm-resume25-reload-" + request[:12]
    runtime = PROJECT / "results/training-vlm-swift-offline-runtime-v1"
    image = PROJECT / "containers/dtk26-sandbox-r1"
    python = shlex.join(["python3", "-B", str(script), "--run", str(run), "--scope-sha", claim["scope_SHA256"]])
    command = ["srun", "--threads=1", f"--jobid={PARENT}", f"--job-name={label}", "--exact", "--immediate=8",
               "--nodes=1", "--ntasks=1", f"--nodelist={NODE}", "--cpus-per-task=4", "--mem=8192M",
               "--gres=none", "--time=00:03:00", "--kill-on-bad-exit=1", APPTAINER, "exec", "--contain", "--no-home",
               "--bind", f"{run}:{run}:ro", "--bind", f"{root}:{root}:ro", "--bind", f"{runtime}:/swift-runtime:ro",
               str(image), "/bin/bash", "-c", "source /opt/dtk/env.sh >&2 && "
               "export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 "
               f"PYTHONPATH={shlex.quote(str(run / 'src') + ':/swift-runtime/site')} && exec {python}"]
    report = dict(request=request, attempted=True, passed=False)
    try:
        with (root / "stdout.log").open("xb") as out, (root / "stderr.log").open("xb") as err:
            result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=185)
        report["srun_rc"] = result.returncode
        if result.returncode == 0:
            with (root / "stdout.log").open("rb") as stream:
                collected = stream.read(65537)
            check(0 < len(collected) <= 65536, "CPU readback response exceeds its bound")
            verdict = json.loads(collected)
            actual = verdict["actual_step"]
            check(re.fullmatch(PARENT + r"\.[0-9]+", actual), "CPU readback has no numbered step")
            rows = []
            for delay in (0, 0.4, 1, 2):
                time.sleep(delay)
                rows = accounting(actual)
                if len(rows) == 1 and rows[0][2] not in ("RUNNING", "PENDING", "COMPLETING"):
                    break
            check(len(rows) == 1, "CPU readback accounting unavailable")
            row = rows[0]
            check(row[1:4] == [label, "COMPLETED", "0:0"] and row[5] == NODE and set(row[6].split(",")) ==
                  {"cpu=4", "mem=8G", "node=1"} and verdict["passed"] is True and verdict["actual_DCU"] == 0,
                  "Independent readback accounting differs")
            report.update(passed=True, verdict=verdict, accounting=row)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        report.update(error_type=type(error).__name__, error_SHA256=digest(str(error).encode()))
    put(root / "terminal.json", report)
    return report


if __name__ == "__main__":
    raw = sys.stdin.buffer.read(65537)
    check(0 < len(raw) <= 65536, "Oversized CPU readback packet")
    print(json.dumps(execute(json.loads(raw), *BINDING), sort_keys=True), flush=True)
