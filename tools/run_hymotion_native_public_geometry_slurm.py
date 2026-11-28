"""Run one native WoodenMesh equivalence step with zero Slurm accelerators."""
import base64
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
COLUMNS = "JobIDRaw,JobName%120,State,ExitCode,ElapsedRaw,NodeList,AllocTRES"
ENV = {**os.environ, "LC_ALL": "C", "TZ": "UTC", "SLURM_TIME_FORMAT": "standard"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def query(*argv):
    result = subprocess.run(argv, env=ENV, capture_output=True, text=True, timeout=12, check=True)
    require(not result.stderr and len(result.stdout) < 2 << 20, "unclean scheduler query")
    return result.stdout.splitlines()


def run(payload, request):
    claim = payload["claim"]
    parent, node, scope = (claim[key] for key in ("parent", "node", "request"))
    label = claim["label"]
    require(re.fullmatch(r"[a-f0-9]{32}", scope) and label == "hymotion-wooden-native-cpu-" + scope[:12],
            "invalid scope or label")
    require((parent, node, claim["CPU"], claim["memory_MiB"], claim["DCU"]) ==
            ("1103606", "f13r1n19", 4, 8192, 0), "unexpected Slurm scope")
    require(not any(os.environ.get(key) for key in ("SLURM_OVERLAP", "SRUN_OVERLAP")), "inherited Slurm overlap")
    require(set(payload["files"]) == set(claim["files"]), "payload file set differs")
    decoded = {}
    for name, pin in claim["files"].items():
        part = Path(name)
        require(not part.is_absolute() and ".." not in part.parts, "invalid payload path")
        data = base64.b64decode(payload["files"][name], validate=True)
        require(len(data) == pin["bytes"] and sha256(data).hexdigest() == pin["SHA256"], "payload bytes differ")
        decoded[name] = data

    result_dir = ROOT / "results" / label
    source = result_dir / "source"
    evidence = result_dir / "evidence"
    epoch = time.time()
    deadline = epoch + 210
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(epoch - 86400))

    def accounting():
        return [fields for line in query("sacct", "-nP", "-S", since, "-j", parent, "-o", COLUMNS)
                if len(fields := line.split("|")) == 7 and fields[1] == label]

    job = query("scontrol", "show", "job", parent, "--oneliner")
    require(len(job) == 1, "parent job unavailable")
    parent_fields = dict(field.split("=", 1) for field in job[0].split() if "=" in field)
    nodes = query("scontrol", "show", "hostnames", parent_fields["NodeList"])
    require(parent_fields["JobState"] == "RUNNING" and parent_fields["UserId"].endswith(f"({os.getuid()})")
            and "gres/dcu=320" in parent_fields["AllocTRES"].split(",")
            and len(set(nodes)) == len(nodes) == 40 and node in nodes, "wrong parent allocation")
    require(not os.path.lexists(result_dir) and not accounting(), "existing scope; reconcile the original")
    result_dir.mkdir(mode=0o700)
    source.mkdir()
    evidence.mkdir()
    for name, data in decoded.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    intent = dict(scope=scope, transport_request=request, epoch=epoch, work_deadline=deadline, parent=parent,
                  node=node, CPU=4, memory_MiB=8192, DCU=0)
    with (result_dir / "intent.json").open("x") as stream:
        json.dump(intent, stream, sort_keys=True)

    script = (
        "set -euo pipefail; ulimit -c 0; source /opt/dtk/env.sh; "
        "export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
        "OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 "
        "ROCR_VISIBLE_DEVICES=-1 PYTHONPATH=/training-runtime/site; "
        "LEFT=$(python3 -B -c "
        + shlex.quote(f"import time;print(int({deadline!r}-time.time()))")
        + '); test "$LEFT" -gt 155; exec /usr/bin/timeout --kill-after=5s "$LEFT" '
        "python3 -B -u /input-stage/tools/check_hymotion_native_public_geometry.py "
        "/input-stage/assets /input-stage/upstream /input-stage/geometry-candidate.private.npz "
        "/evidence/geometry-result.json --native-cpu"
    )
    argv = [
        "srun", f"--jobid={parent}", f"--job-name={label}", "--exact", "--immediate=5",
        "--nodes=1", "--ntasks=1", f"--nodelist={node}", "--cpus-per-task=4", "--mem=8192M",
        "--gres=none", "--time=00:04:00", "--kill-on-bad-exit=1",
        "/public/software/apps/apptainer/1.3.4/bin/apptainer", "exec", "--contain", "--no-home",
        "--pwd", "/", "--bind", f"{source}:/input-stage:ro", "--bind", f"{evidence}:/evidence:rw",
        "--bind", f"{ROOT}/results/training-t06-sdxl-runtime-v1:/training-runtime:ro",
        "--bind", "/opt/hyhal:/opt/hyhal:ro", str(ROOT / "containers/dtk26-sandbox-r1"),
        "/bin/bash", "--noprofile", "--norc", "-c", script,
    ]
    require(math.isfinite(deadline) and deadline - time.time() > 170, "CPU budget too short")
    with (result_dir / "CPU.log").open("xb") as log:
        try:
            child = subprocess.run(argv, env=ENV, stdout=log, stderr=subprocess.STDOUT, timeout=255)
            child_rc = child.returncode
        except subprocess.TimeoutExpired:
            child_rc = None
    rows = []
    for _ in range(12):
        rows = accounting()
        if len(rows) == 1 and rows[0][2].split()[0] not in {"RUNNING", "PENDING", "COMPLETING"}:
            break
        time.sleep(0.65)
    matched = len(rows) == 1 and re.fullmatch(parent + r"\.\d+", rows[0][0]) is not None
    resource_match = matched and rows[0][5:] == [node, "cpu=4,mem=8G,node=1"]
    file = evidence / "geometry-result.json"
    geometry = None
    if file.is_file():
        data = file.read_bytes()
        require(len(data) < 16384, "geometry result exceeds scalar boundary")
        geometry = dict(SHA256=sha256(data).hexdigest(), result=json.loads(data))
    outcome = dict(intent=intent, accounting_columns=COLUMNS.split(","), accounting=rows,
                   resource_match=resource_match, child_rc=child_rc, geometry=geometry,
                   training_updates=0, training_READY=False, log_bytes=(result_dir / "CPU.log").stat().st_size)
    if geometry:
        result = geometry["result"]
        outcome["passed"] = bool(resource_match and child_rc == 0 and rows[0][2:4] == ["COMPLETED", "0:0"]
                                 and set(result["actual_native_cpu_checks"]) == {"Female1", "Male1", "Male2"}
                                 and result["local_input_frames_verified"] == 384
                                 and all(x["passed"] for x in result["actual_native_cpu_checks"].values()))
    else:
        outcome["passed"] = False
    with (result_dir / "outcome.json").open("x") as stream:
        json.dump(outcome, stream, sort_keys=True)
    return outcome


if __name__ == "__main__":
    result = run(json.load(sys.stdin), REQUEST)
    print(json.dumps(dict(request=REQUEST, rc=0, outcome=result), sort_keys=True), flush=True)
