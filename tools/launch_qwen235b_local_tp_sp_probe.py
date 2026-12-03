"""Admit the published two-DCU Qwen TP/SP LoRA component under one Slurm parent."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

from launch_glm53_dsa_hip_backward import field_map, slurm

COMPONENT_MEMORY_MIB = {
    "qwen235b-native-local-tp2sp-lora-bf16-component-v1": 8192,
    "qwen235b-native-local-tp2sp-lora-bf16-hostmem-v2": 32768,
}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--claim", required=True, type=Path)
    parser.add_argument("--claim-sha256", required=True)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--hold", action="append", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    opts = parser.parse_args()
    project = opts.project.resolve(strict=True)
    claim_path = opts.claim.resolve(strict=True)
    raw = claim_path.read_bytes()
    if not claim_path.is_relative_to(project) or sha256(raw).hexdigest() != opts.claim_sha256:
        raise ValueError("Use the exact published claim from the shared project")
    claim = json.loads(raw)
    label = claim["scope"]
    if label not in COMPONENT_MEMORY_MIB or claim["resources"]["memory_mib"] != COMPONENT_MEMORY_MIB[label] or not (
        opts.parent.isdigit() and re.fullmatch(r"f\d+r\d+n\d+", opts.node)
    ):
        raise ValueError("Invalid component label, parent or candidate node")
    for item in claim["source"]:
        code = claim_path.with_name(Path(item["path"]).name)
        if sha256(code.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"The staged component source differs: {code.name}")
    expected_hold_files = {"user-slurm-node-holds.json", "infiniops-slurm-node-hold.json"}
    if {path.name for path in opts.hold} != expected_hold_files or len(opts.hold) != 2:
        raise ValueError("Use the two current user and InfiniOps hold records")
    hold_digests = {}
    for path in opts.hold:
        if not path.resolve(strict=True).is_relative_to(project):
            raise ValueError("Hold record is outside the shared project")
        hold_bytes = path.read_bytes()
        hold = json.loads(hold_bytes)
        if hold["state"] != "RELEASED_BY_USER" and opts.node in hold["nodes"]:
            raise ValueError("The node is reserved for another use")
        hold_digests[path.name] = sha256(hold_bytes).hexdigest()
    mcore = project / "incoming/primus-v26.10.0-megatron-lm-4b4acac9-source-v1"
    receipt_bytes = (mcore / "source-receipt.json").read_bytes()
    if sha256(receipt_bytes).hexdigest() != claim["runtime"]["megatron_lm_source_receipt_sha256"]:
        raise ValueError("The target Megatron tree has a different release receipt")
    manifest = json.loads(receipt_bytes)["manifest"]
    for name in ("megatron/core/tensor_parallel/layers.py", "megatron/core/tensor_parallel/mappings.py"):
        if sha256((mcore / name).read_bytes()).hexdigest() != manifest[name]:
            raise ValueError(f"Pinned tensor-parallel source differs: {name}")

    parent = field_map(slurm("scontrol", "show", "job", "-o", opts.parent)[0])
    if parent["JobState"] != "RUNNING" or not parent["UserId"].endswith(f"({os.getuid()})"):
        raise ValueError("The parent allocation is not held by the launching user")
    if opts.node not in slurm("scontrol", "show", "hostnames", parent["NodeList"]):
        raise ValueError("The device node is outside the parent allocation")
    hardware = field_map(slurm("scontrol", "show", "node", "-o", opts.node)[0])
    if hardware["State"] not in {"MIXED", "ALLOCATED"} or "dcu:Hygon:8" not in hardware["Gres"]:
        raise ValueError("The node is outside the expected Hygon hardware scope")
    accounts = slurm("sacct", "-j", opts.parent, "-n", "-P", "--format=JobID,JobName%128,State")
    if any(line.split("|")[1] == label for line in accounts if line.count("|") >= 2):
        raise ValueError("The immutable component label already has a Slurm step")
    for line in slurm("scontrol", "show", "step", opts.parent, "-o"):
        record = field_map(line)
        if record.get("Name") == label:
            raise ValueError("The immutable component label is in flight")
        if record.get("State") in {"RUNNING", "CONFIGURING", "COMPLETING", "PENDING"}:
            if "gres/" not in record.get("TRES", ""):
                continue
            nodes = record.get("NodeList") or record.get("Nodes")
            if nodes and opts.node in slurm("scontrol", "show", "hostnames", nodes):
                raise ValueError("An active accelerator job occupies the candidate node")
    output = project / "results" / label
    container = project / claim["runtime"]["container_relative_path"]
    interpreter = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
    if not container.is_dir() or not Path(interpreter).is_file():
        raise ValueError("The DTK runtime is not available")
    pythonpath = os.pathsep.join(map(str, [
        mcore,
        project / "results/training-minicpm-hygon-processor-r2/cpu/runtime-site",
        project / "results/training-vlm-swift-offline-runtime-v1/site",
        project / "results/training-qwen-a68952c-swift-initial-CPU-v1/framework",
    ]))
    cmd = [
        "srun", "--threads=1", f"--jobid={opts.parent}", "--nodes=1", "--ntasks=1", "--gres=dcu:2",
        "--exact", f"--mem={COMPONENT_MEMORY_MIB[label]}M", "--immediate=8", "--time=3", "--kill-on-bad-exit=1",
        f"--nodelist={opts.node}", f"--job-name={label}", interpreter, "exec", "--no-home", "--pwd", "/",
        "--bind", f"{project}:{project}:ro,{output}:{output}:rw,/opt/hyhal:/opt/hyhal:ro",
        str(container), "/bin/bash", "-c", 'set -e; source /opt/dtk/env.sh; exec "$@"', label,
        "env", "PYTHONNOUSERSITE=1", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", f"PYTHONPATH={pythonpath}",
        f"HOME={output}", "python3", "-B", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
        str(claim_path.with_name("check_qwen235b_local_tp_lora_cpu.py")), "--device", "cuda", "--sequence-only",
    ]
    if not opts.execute:
        print(json.dumps(cmd))
        return
    output.mkdir(mode=0o700)
    with (output / "intent.json").open("x", encoding="utf-8") as handle:
        json.dump({"scope": label, "argv": cmd, "claim_sha256": opts.claim_sha256, "hold_sha256": hold_digests,
                   "created_utc": datetime.now(timezone.utc).isoformat()}, handle)
        handle.flush()
        os.fsync(handle.fileno())
    with (output / "stdout").open("xb") as stdout, (output / "stderr").open("xb") as stderr:
        launched = subprocess.run(cmd, stdout=stdout, stderr=stderr, timeout=190)
    print(json.dumps({"scope": label, "returncode": launched.returncode, "result_directory": str(output)}))
    raise SystemExit(launched.returncode)


if __name__ == "__main__":
    main()
