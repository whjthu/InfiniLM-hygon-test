"""Launch the native HY-Motion text-only validation beside one verified standby."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
MODEL = ROOT / "candidates/training-hymotion-clip-text-only-32bd642-v1"
RUNTIME = ROOT / "results/training-t06-sdxl-runtime-v1"
CONTAINER = ROOT / "containers/dtk26-sandbox-r1"
APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"


def exact(value, pin):
    return len(value) == pin["bytes"] and sha256(value).hexdigest() == pin["SHA256"]


def check_placement(claim, label):
    parent, node = claim["parent"], claim["node"]
    if (parent, node, claim["cpu_cores"], claim["gpu_cards"]) != ("1103606", "f13r1n14", 4, 0):
        raise ValueError("exact CPU-only node allocation required")
    result = subprocess.run(["scontrol", "show", "step", "-o", parent],
                            capture_output=True, text=True, timeout=8, check=True)
    records = [dict(term.split("=", 1) for term in line.split() if "=" in term)
               for line in result.stdout.splitlines()]
    relevant = [row for row in records if row.get("NodeList") == node]
    if (len(relevant) != 1 or any(row.get("Name") == label for row in records)
            or (relevant[0].get("StepId"), relevant[0].get("State"), relevant[0].get("TRES"))
            != (claim["standby_step"], "RUNNING", "cpu=8,gres/dcu=8,mem=16G,node=1")):
        raise ValueError("expected one exact active original standby on this node")


def launch(claim, worker, upstream, reserved):
    request = claim["request"]
    if not re.fullmatch(r"[a-f0-9]{32}", request) or claim["node"] in reserved or os.geteuid() != 154459:
        raise ValueError("exact CPU text validation authority required")
    if (not exact(worker, claim["worker"])
            or set(upstream) != set(claim["upstream_files"])
            or any(not exact(value, claim["upstream_files"][name]) for name, value in upstream.items())):
        raise ValueError("published native source differs")
    if (not exact((MODEL / "receipt.json").read_bytes(), claim["asset_receipt"])
            or (MODEL / "model.safetensors").stat().st_size != claim["asset_files"]["model.safetensors"]["bytes"]):
        raise ValueError("verified text derivative is required")
    if any(not item.is_dir() for item in (RUNTIME / "site", CONTAINER, Path("/opt/hyhal"))):
        raise ValueError("missing CPU container or runtime")
    label = "hymotion-cliptext-native-" + request[:12]
    check_placement(claim, label)
    epoch = time.time()
    root = ROOT / "results" / label
    root.mkdir(mode=0o700)
    source, evidence = root / "source", root / "evidence"
    source.mkdir(mode=0o700)
    evidence.mkdir(mode=0o700)
    claim = dict(claim, epoch=epoch, worker_deadline=epoch + 220)
    for name, raw in {**upstream, "inside.py": worker, "CLAIM.json": json.dumps(claim).encode()}.items():
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as file:
            file.write(raw)
    env = dict(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", USE_HF_MODELS="0",
               HY_MOTION_CLIP_PATH="/input-clip", PYTHONPATH="/input-stage:/training-runtime/site",
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    budget = shlex.quote(f"import time; print(int({claim['worker_deadline']!r}-time.time()))")
    script = ("set -eo pipefail; ulimit -c 0; source /opt/dtk/env.sh >/dev/null; export "
              + " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())
              + f'; LEFT=$(/usr/bin/python3 -B -c {budget}); test "$LEFT" -gt 15; '
              + 'exec /usr/bin/timeout --kill-after=5s "$LEFT" /usr/bin/python3 -B -u /input-stage/inside.py')
    argv = ["srun", "--jobid=" + claim["parent"], "--job-name=" + label, "--exact", "--immediate=5", "--threads=1",
            "--nodes=1", "--ntasks=1", "--nodelist=" + claim["node"], "--cpus-per-task=4", "--mem=8192M",
            "--gres=none", "--time=00:04:00", "/bin/bash", "--noprofile", "--norc", "-c",
            'set -eu; test "${SLURM_JOB_ID-}" = "$1"; shift; '
            'for key in SLURM_JOB_ID SLURM_STEP_ID SLURM_STEP_GPUS SLURM_GPUS_ON_NODE; do '
            'if [[ -v $key ]]; then export "APPTAINERENV_${key}=${!key}"; fi; done; exec "$@"',
            "native-slurm", claim["parent"], APPTAINER, "exec", "--containall", "--no-mount", "home,cwd", "--pwd", "/"]
    for path, mount, mode in ((source, "/input-stage", "ro"), (evidence, "/evidence", "rw"),
                              (MODEL, "/input-clip", "ro"), (RUNTIME, "/training-runtime", "ro"),
                              (Path("/opt/hyhal"), "/opt/hyhal", "ro")):
        argv += ["--bind", f"{path}:{mount}:{mode}"]
    argv += [str(CONTAINER), "/bin/bash", "--noprofile", "--norc", "-c", script]
    with (root / "intent.json").open("x", encoding="utf8") as file:
        json.dump(dict(request=request, label=label, epoch=epoch, node=claim["node"], argv=argv), file)
        file.flush()
        os.fsync(file.fileno())
    with (root / "CPU.log").open("xb") as log:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    return dict(request=request, label=label, pid=child.pid, root=str(root))
