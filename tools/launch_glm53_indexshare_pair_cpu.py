"""Admit one GLM-5.3 IndexShare CPU check with bounded, persistent logs."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from check_primus_dtk_provider import read_pinned
from launch_glm53_dsa_hip_backward import field_map, slurm


LABEL = "glm53-original-indexshare-layer2-layer3-cpu-logged-v3"
WORKER_PIN = "461f46f4661698a9a1a97f27c408495eb64cd07bf297e3e9ae333848e9917999"
PROVIDER_PIN = "0e0689a786aef2a846c30f77c4c021e1dfd5748dba6f3511b5f61acbde44f7fc"


def records(parent):
    options = ("sacct", "-n", "-P", "--duplicates", "-j", parent, "-o", "JobIDRaw,JobName%128,State,ExitCode,ElapsedRaw")
    return [row.split("|") for row in slurm(*options) if "|" in row]


def options(root, entry, parent, node, holds):
    if parent != "1194900" or node != "f13r4n17":
        raise ValueError("Use the admitted diagnostic CPU scope")
    job = field_map(slurm("scontrol", "show", "job", "-o", parent)[0])
    if (job["JobState"] != "RUNNING" or not job["UserId"].endswith(f"({os.getuid()})")
            or node not in slurm("scontrol", "show", "hostnames", job["NodeList"])):
        raise ValueError("The original node no longer belongs to the owned parent")
    if {p.name for p in holds} != {"user-slurm-node-holds.json", "infiniops-slurm-node-hold.json"} or len(holds) != 2:
        raise ValueError("Provide both current user hold records")
    for path in holds:
        hold = json.loads(path.read_bytes())
        if hold["state"] != "RELEASED_BY_USER" and node in hold["nodes"]:
            raise ValueError("The node is held for another purpose")

    history = records(parent)
    old = [row for row in history if row[0] == "1194900.4468"]
    if len(old) != 1 or old[0][2:] != ["CANCELLED by 0", "0:9", "78"]:
        raise ValueError(f"Reconcile the known stopped original CPU step first: {old}")
    unobserved = root / "incoming/100b-glm53-original-indexshare-layer2-layer3-cpu-observed-v2"
    if unobserved.exists() or any(row[1] in (LABEL, "glm53-original-indexshare-layer2-layer3-cpu-observed-v2") for row in history):
        raise ValueError("An original or successor intent must be reconciled without resubmission")

    original = root / "incoming/100b-glm53-official-bf16-first-attention-cpu-8f2c074d-v1"
    framework = original / "site"
    read_pinned(framework / "transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py", PROVIDER_PIN)
    worker = entry / "check_glm53_original_bf16_indexshare_pair.py"
    read_pinned(worker, WORKER_PIN)
    app = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
    container = root / "containers/dtk26-sandbox-r1"
    if not container.is_dir() or not Path(app).is_file():
        raise ValueError("The actual DTK sandbox is unavailable")
    return [
        "srun", "--threads=1", "--verbose", f"--jobid={parent}", "--nodes=1", "--ntasks=1", "--gres=none",
        "--exact", "--mem=12288M", "--time=5", "--immediate=8", "--kill-on-bad-exit=1",
        f"--nodelist={node}", f"--job-name={LABEL}", app, "exec", "--no-home", "--pwd", "/", "--bind",
        f"{root}:{root}:ro,/opt/hyhal:/opt/hyhal:ro", str(container),
        "/bin/bash", "-c", 'set -e; source /opt/dtk/env.sh; exec "$@"', LABEL, "env",
        "CUDA_VISIBLE_DEVICES=", "HIP_VISIBLE_DEVICES=", "ROCR_VISIBLE_DEVICES=", "OMP_NUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1", "PYTHONNOUSERSITE=1", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1",
        f"PYTHONPATH={framework}:{original}", "python3", "-B", "-u", str(worker),
        "--metadata", str(root / "control/glm53-official-bf16-r1/publisher-metadata"),
        "--archive", str(root / "datasets/models/GLM-5.3-BF16/.archive-abf42e6c-v1"),
    ]


def now():
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--hold", action="append", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    entry = Path(__file__).resolve().parent
    if entry != root / "incoming/100b-glm53-indexshare-pair-cpu-logged-v3":
        raise ValueError("Use the qualified shared launcher package")
    argv = options(root, entry, args.parent, args.node, args.hold)
    output = root / "results" / LABEL
    if output.exists():
        raise ValueError("Existing scoped output or intent requires independent reconciliation")
    if not args.execute:
        print(json.dumps({"state": "DRY_PASS", "argv": argv, "utc": now()}))
        sys.exit(0)
    output.mkdir(mode=0o700)
    with (output / "intent.json").open("x", encoding="utf-8") as file:
        json.dump({"argv": argv, "worker_sha256": WORKER_PIN, "started_at": now()}, file, sort_keys=True)
        file.flush()
        os.fsync(file.fileno())
    with (output / "stdout").open("x") as out, (output / "stderr").open("x") as err:
        try:
            rc = subprocess.run(argv, stdout=out, stderr=err, timeout=315).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    stage = {"srun_rc": rc, "utc": now(), "accounting": [row for row in records(args.parent) if row[1] == LABEL]}
    with (output / "observed-exit.json").open("x", encoding="utf-8") as file:
        json.dump(stage, file, sort_keys=True)
    print(json.dumps(stage, sort_keys=True))
    raise SystemExit(rc)
