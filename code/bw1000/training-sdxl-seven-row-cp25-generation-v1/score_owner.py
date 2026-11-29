"""Dispatch one zero-GRES CPU score step under the owned project allocation."""

from base64 import b64decode
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
CANDIDATE = ROOT / "results/sdxl-seven-cp25-six-af14798a7a13405f98aba6cbddd76869/durable/once"
OLD = ROOT / "results/sdxl-cc0-cp25-pairs-fp32-94f0acaeec61/durable/pair-once"
CLIP = ROOT / "results/zimage-style18-openai-clip-B32-runtime-v1"
NAMES = {"score_owner.py", "score.py", "score_cpu_four.py", "score_cpu_prior.py", "comparison.py", "plan.py",
         "checkpoint.py", "PLAN.json", "generation-result.json", "controls-2765.json", "controls-2823.json",
         "base_owner.py", "placement.py"}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def folder(request):
    need(re.fullmatch(r"[a-f0-9]{32}", request), "Invalid score request")
    return ROOT / "results" / ("sdxl-seven-clip-" + request)


def start(payload, claim_sha, revision):
    raw = b64decode(payload["claim"], validate=True)
    claim = json.loads(raw)
    need(sha256(raw).hexdigest() == claim_sha and os.getuid() == 154459
         and (claim["parent"], claim["node"], claim["DCU"]) == ("1103606", "f13r1n19", 0)
         and re.fullmatch(r"[a-f0-9]{40}", revision), "Invalid zero-GRES score claim")
    for field in ("user_hold", "infiniops_hold", "ordinary_roster"):
        body = b64decode(payload[field], validate=True)
        scope = json.loads(body)
        nodes = scope["nodes"] if field != "ordinary_roster" else [row["predecessor"]["node"] for row in scope["policies"]]
        need(sha256(body).hexdigest() == claim[field] and claim["node"] not in nodes, "Node excluded by roster")
    files = {name: b64decode(value, validate=True) for name, value in payload["files"].items()}
    need(set(files) == NAMES and {k: sha256(v).hexdigest() for k, v in files.items()} == claim["source"],
         "Exact score source differs")
    root = folder(claim["request"])
    root.mkdir(mode=0o700)
    for name, data in {**files, "claim.json": raw}.items():
        with (root / name).open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    with (root / "owner.err").open("xb") as err:
        proc = subprocess.Popen(["/usr/local/python3.12/bin/python3", "-B", str(root / "score_owner.py"), str(root)],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, start_new_session=True)
    stat = (Path("/proc") / str(proc.pid) / "stat").read_text().rsplit(")", 1)[1].split()
    receipt = dict(score_request=claim["request"], pid=proc.pid, startticks=int(stat[19]), publication=revision,
                   host_boot_SHA256=sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest())
    with (root / "launch.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, sort_keys=True)
    return receipt


def compute(root, claim):
    import base_owner as base
    import socket

    need(socket.gethostname().split(".")[0] == base.NODE and os.environ.get("SLURM_JOB_ID") == base.PARENT
         and os.environ.get("SLURM_STEP_ID", "").isdecimal(), "Wrong numbered CPU score step")
    image = ROOT / "containers/dtk26-sandbox-r1"
    out = root / "durable"
    with tempfile.TemporaryDirectory(prefix="sdxl-seven-clip-", dir="/tmp") as tmp:
        mounts = ((root, "/score-scope", "ro"), (out, "/score-out", "rw"), (CANDIDATE, "/seven-generation", "ro"),
                  (OLD, "/old-generation", "ro"), (CLIP, "/clip-runtime", "ro"), (base.RUNTIME, "/training-runtime", "ro"),
                  (Path(tmp), "/tmp", "rw"), (Path("/usr/local/hyhal"), "/opt/hyhal", "ro"))
        guest = [base.APP, "exec", "--contain", "--no-mount", "home,cwd", "--pwd", "/"]
        for host, path, mode in mounts:
            guest += ["--bind", f"{host}:{path}:{mode}"]
        shell = ('set -euo pipefail; ulimit -c 0; source /opt/dtk/env.sh >&2; '
                 'export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 '
                 'PYTHONPATH=/training-runtime/site PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 '
                 'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HOME=/tmp OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1; '
                 'exec /usr/bin/python3 -B /score-scope/score.py "$1"')
        guest += [str(image), "/bin/bash", "--noprofile", "--norc", "-c", shell, "score", claim["request"]]
        return subprocess.run(guest, stdin=subprocess.DEVNULL, timeout=165).returncode


def drive(root):
    import base_owner as base
    import placement

    claim = json.loads(base.bounded(root / "claim.json"))
    need(root == folder(claim["request"]), "Score namespace differs")
    label = "sdxl-seven-clip-" + claim["request"][:12]
    outcome = dict(request=claim["request"], passed=False, planned_pairs=6)
    try:
        base.allocation(placement.run)
        need(not placement.accounting(label), "Score request already used")
        image = ROOT / "containers/dtk26-sandbox-r1"
        stamp = image.lstat()
        need([stamp.st_ino, stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns] == claim["image_stamp"],
             "Score runtime identity differs")
        out = root / "durable"
        out.mkdir(mode=0o700)
        cmd = ["srun", "--threads=1", "--exact", "--immediate=8", "--jobid=" + base.PARENT, "--nodes=1",
               "--ntasks=1", "--nodelist=" + base.NODE, "--cpus-per-task=4", "--mem=8G", "--gres=none",
               "--time=00:03:00", "--job-name=" + label, base.HOST, "-B", str(root / "score_owner.py"),
               str(root), "compute"]
        with (root / "cpu.log").open("xb") as stdout, (root / "cpu.err").open("xb") as stderr:
            rc = subprocess.run(cmd, stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL, timeout=190).returncode
        row = placement.terminal_row(label)
        outcome.update(accounting=row, rc=rc)
        need(rc == 0 and row[2:4] == ["COMPLETED", "0:0"] and row[5] == base.NODE
             and set(row[6].split(",")) == {"cpu=4", "mem=8G", "node=1"}, "Original CPU score step did not pass")
        raw = base.bounded(out / "result.json")
        result = json.loads(raw)
        need(result["request"] == claim["request"], "Score result request differs")
        outcome.update(passed=result["counts"] == {"scored": 6, "error": 0, "missing": 0},
                       result_SHA256=sha256(raw).hexdigest(), result=result)
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
        outcome.update(error_type=type(error).__name__, error_SHA256=sha256(str(error).encode()).hexdigest())
    base.write(root / "outcome.json", base.wire(outcome))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2:] == ["compute"]:
        raise SystemExit(compute(root, json.loads((root / "claim.json").read_bytes())))
    drive(root)
