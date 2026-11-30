"""Launch the frozen LLaVA supervision-boundary audit through a zero-DCU Slurm step."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import time


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
PARENT = "1103606"
NODE = "f13r1n14"
STANDBY = "1103606.5814"
ORIGINAL = ROOT / "incoming/training-llava-clevr-native64-cpu-v1-d14768cf8bac"
SOURCE_PINS = {
    "probe.py": "446d4d0b27d9eff6488a6ebe07bce959fdf6e81b4f708e805c7c6cd237183aaf",
    "INPUTS.json": "d00032b2f0e5eced239d87b2d3f3164c43f369bc3796b0a1180913f3a8950b8b",
    "MODEL_METADATA.json": "9d3a56a41f66e07a8b45209ae5dba4325b0265e3908a39767112a4dd0ddfd258",
    "VISION_FILES.json": "75ee6a875b49a53c749cf7091de9c070c3276ef488a1af6ba3d2dab0571d551b",
    "FRAMEWORK_FILES.json": "e54fd2031287277d1823a4a703d6dc0540067809d3d0f505c6e081cf4c5cec41",
}


def show(*args):
    return subprocess.run(args, capture_output=True, text=True, check=True, timeout=8).stdout


def fields(line):
    return dict(part.split("=", 1) for part in line.split() if "=" in part)


def check_node(label):
    steps = [fields(line) for line in show("scontrol", "show", "step", "-o", PARENT).splitlines()]
    if any(step.get("Name") == label for step in steps):
        raise RuntimeError("audit already present in controller")
    active = [step for step in steps if step.get("Nodes") == NODE or step.get("NodeList") == NODE]
    if len(active) != 1 or active[0].get("StepId") != STANDBY or active[0].get("State") != "RUNNING":
        raise RuntimeError("expected the original standalone standby step on the audit node")
    if "gres/dcu=8" not in active[0].get("TRES", "").split(","):
        raise RuntimeError("standby resource evidence missing")


def launch(request, audit, audit_sha, reserved_nodes):
    if not re.fullmatch(r"[0-9a-f]{32}", request):
        raise ValueError("expected an exact 32-character request")
    if NODE in reserved_nodes or sha256(audit).hexdigest() != audit_sha:
        raise ValueError("scope or audit SHA mismatch")
    label = "llava-eos-label-boundary-" + request[:12]
    target = ROOT / "results" / label
    if target.exists():
        raise FileExistsError(target)
    for name, expected in SOURCE_PINS.items():
        raw = (ORIGINAL / "source" / name).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("original input manifest changed: " + name)
    mounts = {
        "/original-source": ORIGINAL / "source",
        "/clevr-train": ORIGINAL / "input",
        "/clevr-metadata": ROOT / "results/training-vlm-T03-T04-metadata-v2/llava/model",
        "/vision": ROOT / "results/training-qwen-vision014-CPU-v2/vision",
        "/clevr-framework": ROOT / "results/training-qwen-a68952c-swift-initial-CPU-v1/framework",
        "/swift-runtime": ROOT / "results/training-vlm-swift-offline-runtime-v1",
    }
    policy = ROOT / "results/training-llava-original-model18-v1/model/generation_config.json"
    image = ROOT / "containers/dtk26-sandbox-r1"
    if any(not path.is_dir() for path in [*mounts.values(), image]):
        raise ValueError("required input directory missing")
    if sha256(policy.read_bytes()).hexdigest() != "f58d4aaa30f8b5c1453e287454ee10385af19770510dd59cbb7afbab5c2d7781":
        raise ValueError("production generation policy changed")
    check_node(label)
    target.mkdir(mode=0o700)
    run = target / "run"
    src = target / "source"
    for folder in (run, src, run / "home", run / "tmp"):
        folder.mkdir(mode=0o700)
    (src / "audit.py").write_bytes(audit)
    argv = [
        "srun", f"--jobid={PARENT}", "--exact", "--immediate=5", "--threads=1",
        f"--nodelist={NODE}", "--nodes=1", "--ntasks=1", "--cpus-per-task=8",
        "--mem=12288M", "--gres=none", "--time=00:04:00", f"--job-name={label}",
        "/bin/bash", "--noprofile", "--norc", "-c",
        'set -eu; test "${SLURM_JOB_ID-}" = "$1"; shift; '
        'case "${SLURM_STEP_ID-}" in ""|*[!0-9]*) exit 4;; esac; '
        'for key in SLURM_JOB_ID SLURM_STEP_ID SLURM_STEP_GPUS SLURM_GPUS_ON_NODE; do '
        'if [[ -v $key ]]; then export "APPTAINERENV_${key}=${!key}"; fi; done; exec "$@"',
        "native-slurm", PARENT,
        "/public/software/apps/apptainer/1.3.4/bin/apptainer", "exec", "--containall",
        "--no-mount", "home,cwd", "--pwd", "/",
    ]
    for dest, path in {**mounts, "/generation-policy.json": policy, "/audit": src}.items():
        argv += ["--bind", f"{path}:{dest}:ro"]
    argv += [
        "--bind", f"{run}:/clevr-run", str(image), "/bin/bash", "--noprofile", "--norc", "-c",
        "set -eo pipefail; source /opt/dtk/env.sh >/dev/null; "
        "export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 "
        "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 "
        "PYTHONPATH=/vision:/swift-runtime/site HOME=/clevr-run/home TMPDIR=/clevr-run/tmp; "
        'printf "native_cpu_job=%s step=%s node=%s\n" "${SLURM_JOB_ID-}" "${SLURM_STEP_ID-}" "$(hostname -s)"; '
        'exec /usr/bin/python3 -B "$@"', "native-cpu", "/audit/audit.py",
        "--source", "/original-source/probe.py", "native", "--parent", PARENT, "--node", NODE, "--seconds", "210",
        "--data", "/clevr-train", "--binding", "/original-source/INPUTS.json",
        "--binding-sha256", SOURCE_PINS["INPUTS.json"], "--metadata", "/clevr-metadata",
        "--framework", "/clevr-framework", "--model-pins", "/original-source/MODEL_METADATA.json",
        "--vision-pins", "/original-source/VISION_FILES.json",
        "--framework-pins", "/original-source/FRAMEWORK_FILES.json", "--output", "/clevr-run/result.json",
    ]
    intent = dict(request=request, label=label, node=NODE, parent=PARENT, target=str(target),
                  audit_sha256=audit_sha, origin_epoch=time.time(), argv=argv)
    with (target / "intent.json").open("x") as out:
        json.dump(intent, out, sort_keys=True)
        out.flush()
        os.fsync(out.fileno())
    with (target / "srun.log").open("xb") as log:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    handle = dict(pid=child.pid, launch_returned=True, **{k: intent[k] for k in ("request", "label", "target")})
    (target / "launch.json").write_text(json.dumps(handle, sort_keys=True), encoding="utf-8")
    return handle
