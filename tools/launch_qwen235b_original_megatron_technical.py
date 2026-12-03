"""Admit one whole-model 16-DCU Qwen technical update through the native Slurm entry."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

from check_primus_dtk_provider import read_pinned
from launch_glm53_dsa_hip_backward import field_map, slurm

RUNNER_DEPENDENCIES = {
    "check_primus_dtk_provider.py": "d2b94fcdc79f346ca50d7573ff59e3e0be879aedda5467b3a24e9b64b6d3f909",
    "check_qwen235b_lora_preflight.py": "ec93e941458c76f289e9ca710103166b1497386543a3bb695eb38d356b03c798",
    "primus_qwen235b_hf_partition.py": "10f80476aa689bfeb022dc1338ea6555d0203a7a98074905026ee02d4aca7eeb",
    "qwen235b_frozen_megatron_data.py": "9dd3e871453bb7c1e00f20f6f69b69ec23f711189d804e6eae3a84fec1c22e4b",
    "primus_qwen235b_local_tp_lora.py": "44ff3bee38666dbb1384770337ada1028196719f7bb6a88e45debd99bf85575a",
    "qwen235b_megatron_rank_preflight.py": "c68aeec6ea93bf39346b784b5721033b8761322ecde2d3cda31a169b3c8a7452",
}
ORIGINAL_SCOPE = "qwen235b-instruct-2507-local-bf16-tp4-pp4-ep4-16dcu-one-update-v1"
ORIGINAL_PLAN_SHA256 = "4e7e212d834f35aec10e228f5864fc4f4b565cf438b81a67c10547103e02f672"
HELPER_SCOPE = "qwen235b-instruct-2507-local-bf16-tp4-pp4-ep4-16dcu-readonly-helper-v3"


def verified_cli_report(raw: bytes, plan_sha: str, argv_sha: str) -> dict:
    records = []
    for line in raw.splitlines():
        if not line.lstrip().startswith(b"{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and "native_cli_accepted" in row:
            records.append(row)
    if len(records) != 1:
        raise ValueError("Expected exactly one native argument check record in the pinned log")
    record = records[0]
    expected = {
        "native_cli_accepted": True,
        "visible_device_count": 1,
        "configured_rank_count": 16,
        "actual_distributed_ranks": 0,
        "checkpoint_payload_bytes_read": 0,
        "optimizer_updates": 0,
        "plan_sha256": plan_sha,
        "validated_megatron_argv_sha256": argv_sha,
        "native_model_config": "GPTModelConfig",
        "native_run_config": "PretrainConfigContainer",
    }
    if any(type(record.get(key)) is not type(val) or record.get(key) != val for key, val in expected.items()):
        raise ValueError("Recorded one-DCU validation differs from the exact plan and argument list")
    if not re.fullmatch(r"\d+\.\d+", record.get("slurm_step", "")):
        raise ValueError("Native argument validation lacks its original numbered Slurm step")
    return record


def verify_nodes(parent: str, nodes: tuple[str, str], label: str) -> list[dict]:
    allocation = field_map(slurm("scontrol", "show", "job", "-o", parent)[0])
    if allocation["JobState"] != "RUNNING" or not allocation["UserId"].endswith(f"({os.getuid()})"):
        raise ValueError("Requested parent does not belong to the launching user")
    if not set(nodes) <= set(slurm("scontrol", "show", "hostnames", allocation["NodeList"])):
        raise ValueError("All workers must be in the same negotiated Slurm parent")
    prior = slurm("sacct", "-j", parent, "-n", "-P", "--format=JobID,JobName%128,State")
    if any(line.split("|")[1] == label for line in prior if line.count("|") >= 2):
        raise ValueError("This immutable 16-DCU scope already has a step")
    for line in slurm("scontrol", "show", "step", parent, "-o"):
        row = field_map(line)
        if row.get("Name") == label:
            raise ValueError("This 16-DCU scope is in flight")
        if row.get("State") in ("RUNNING", "CONFIGURING", "COMPLETING", "PENDING") and "gres/" in row.get("TRES", ""):
            active_nodes = row.get("NodeList") or row.get("Nodes")
            if active_nodes and set(nodes) & set(slurm("scontrol", "show", "hostnames", active_nodes)):
                raise ValueError("A selected node already has an accelerator step")
    selected = []
    for node in nodes:
        props = field_map(slurm("scontrol", "show", "node", "-o", node)[0])
        if props["State"] not in ("MIXED", "ALLOCATED") or "dcu:Hygon:8" not in props["Gres"]:
            raise ValueError(f"{node} is not an eligible eight-DCU Hygon node")
        selected.append({"name": node, "state": props["State"], "gres": props["Gres"], "slurm_reported_memory_mib": props["RealMemory"]})
    return selected


def verify_native_dataset_provider(opts, plan, project):
    if not (opts.original_plan and opts.dataset_qualification and opts.dataset_qualification_sha256):
        raise ValueError("The read-only helper scope requires its original plan and real CPU qualification")
    original = json.loads(read_pinned(opts.original_plan, ORIGINAL_PLAN_SHA256))
    permitted = {**original, "scope": HELPER_SCOPE,
                 "rank_receipt_directory": str(project / "results" / HELPER_SCOPE / "ranks")}
    if plan != permitted:
        raise ValueError("Only the scope and output identity may change for this original one-step rerun")
    previous = slurm("sacct", "-j", "1194900.4465", "--duplicates", "-n", "-P", "-o", "JobIDRaw,State,ExitCode")
    if [row for row in previous if row.startswith("1194900.4465|")] != ["1194900.4465|FAILED|1:0"]:
        raise ValueError("The original attempt has not closed with the exact native terminal record")
    old_output = project / "results" / ORIGINAL_SCOPE
    raw_error = read_pinned(old_output / "stderr", "043a2b228ea97a6bcdd9475f5e1c197a94fbcf3a1a050dd7db9e5382ce009631")
    if b"cannot open output file helpers_cpp.cpython-310-x86_64-linux-gnu.so: Read-only file system" not in raw_error:
        raise ValueError("The original attempt failed for a different reason")
    qualification = opts.dataset_qualification.resolve(strict=True)
    if qualification != project / "incoming/qwen235b-megatron-provider-plus-prebuilt-helper-v1/qualification-receipt.json":
        raise ValueError("Use the independently qualified immutable provider package")
    report = json.loads(read_pinned(qualification, opts.dataset_qualification_sha256))
    if report.get("rc") != 0 or report.get("no_recompile") is not True or len(report.get("native", [])) != 1:
        raise ValueError("No passing original compile-helper and native import receipt")
    native = report["native"][0]
    step, *_ = report["actual"][0].split("|")
    if not re.fullmatch(r"1194900\.\d+", step):
        raise ValueError("Missing the real zero-GRES provider qualification step")
    records = slurm("sacct", "-j", step, "--duplicates", "-n", "-P", "-o", "JobIDRaw,State,ExitCode,AllocTRES%96")
    terminal = [row.split("|") for row in records if row.startswith(step + "|")]
    if (len(terminal) != 1 or terminal[0][1:3] != ["COMPLETED", "0:0"]
            or "gres/" in terminal[0][3]):
        raise ValueError("The provider qualification has not reached its original successful terminal")
    provider = qualification.parent / "provider"
    expected_mount = provider / "megatron/core/datasets"
    if (native.get("original_mcore_path") != str(expected_mount)
            or native.get("mounted_read_only") is not True or native.get("make_up_to_date") is not True
            or native.get("original_compile_helpers_rc") != 0 or not native.get("exported_functions")
            or native.get("native_import") != "megatron.core.datasets.helpers_cpp"):
        raise ValueError("Native import did not exercise the same read-only training provider")
    receipt = json.loads(read_pinned(provider / "provider-install-receipt.json", report["install_receipt_sha256"]))
    if native["artifact_sha256"] != receipt["artifact_sha256"]:
        raise ValueError("The installed provider artifact differs from its native CPU verification")
    read_pinned(expected_mount / "helpers_cpp.cpython-310-x86_64-linux-gnu.so", receipt["artifact_sha256"])
    for name, sha in receipt["source_tree"].items():
        source = (provider / name).resolve(strict=True)
        if not source.is_relative_to(provider):
            raise ValueError("The verified provider must be fully contained in its immutable package")
        read_pinned(source, sha)
    return provider, step


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--verified-cli", type=Path, required=True)
    parser.add_argument("--verified-cli-sha256", required=True)
    parser.add_argument("--original-plan", type=Path)
    parser.add_argument("--dataset-qualification", type=Path)
    parser.add_argument("--dataset-qualification-sha256")
    parser.add_argument("--parent", required=True)
    parser.add_argument("--node", action="append", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--hold", action="append", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    opts = parser.parse_args()
    nodes = tuple(sorted(set(opts.node)))
    if len(nodes) != 2 or len(opts.node) != 2 or not all(re.fullmatch(r"f\d+r\d+n\d+", n) for n in nodes):
        raise ValueError("Provide two distinct exact Hygon nodes")
    if not opts.parent.isdigit() or not 1024 <= opts.port <= 65535:
        raise ValueError("Provide the actual Slurm parent and rendezvous port")
    plan = json.loads(read_pinned(opts.plan, opts.plan_sha256))
    label = plan["scope"]
    if label not in (ORIGINAL_SCOPE, HELPER_SCOPE):
        raise ValueError("This entry admits only the exact 16-DCU original-model technical scope")
    project = Path(plan["shared_root"]).resolve(strict=True)
    argv_sha = sha256(json.dumps(plan["megatron_argv_candidate"], separators=(",", ":")).encode()).hexdigest()
    cli_plan_sha = ORIGINAL_PLAN_SHA256 if label == HELPER_SCOPE else opts.plan_sha256
    cli = verified_cli_report(read_pinned(opts.verified_cli, opts.verified_cli_sha256), cli_plan_sha, argv_sha)
    required_holds = {"user-slurm-node-holds.json", "infiniops-slurm-node-hold.json"}
    if len(opts.hold) != 2 or {p.name for p in opts.hold} != required_holds:
        raise ValueError("Provide both current node hold records")
    for path in opts.hold:
        hold = json.loads(path.read_bytes())
        if hold["state"] != "RELEASED_BY_USER" and set(nodes) & set(hold["nodes"]):
            raise ValueError("A current hold reserves a selected node")
    native_packages = project / "incoming/primus-v26.10.0-megatron-lm-4b4acac9-source-v1"
    read_pinned(native_packages / "source-receipt.json", "ea5ef1794b2159612bd02e17328789d222fb1e47acfed8d1a55429ea96a1f427")
    qualifier = None
    if label == HELPER_SCOPE:
        native_packages, qualifier = verify_native_dataset_provider(opts, plan, project)
    elif opts.original_plan or opts.dataset_qualification or opts.dataset_qualification_sha256:
        raise ValueError("The original scope does not accept a changed dataset provider")
    primus = project / "incoming/amd-primus-v26.10.0-b66e63e1-source-v1"
    read_pinned(primus / "source-receipt.json", "9e752119650fa28c6c3d2ff7cd07e07886767fa8b02a7a74772701a49b3f14ce")
    plan_path = opts.plan.resolve(strict=True)
    bundle = plan_path.parent
    if not bundle.is_relative_to(project):
        raise ValueError("Install the immutable plan and sources onto project shared storage")
    worker = bundle / Path(plan["entry"]).name
    read_pinned(worker, plan["entry_sha256"])
    for name, sha in RUNNER_DEPENDENCIES.items():
        read_pinned(bundle / name, sha)
    read_pinned(Path(plan["checkpoint"]) / "config.json", plan["config_sha256"])
    read_pinned(Path(plan["checkpoint"]) / "model.safetensors.index.json", plan["index_sha256"])
    read_pinned(Path(plan["data"]) / "receipt.json", plan["data_receipt_sha256"])
    admission = verify_nodes(opts.parent, nodes, label)
    container = project / "containers/dtk26-sandbox-r1"
    app = Path("/public/software/apps/apptainer/1.3.4/bin/apptainer")
    if not (container.is_dir() and app.is_file()):
        raise ValueError("The previously qualified DTK container entry is unavailable")
    output = Path(plan["rank_receipt_directory"]).parent
    if output.resolve() != project / "results" / label:
        raise ValueError("The one-update scope requires its exact new shared output directory")
    pythonpath = os.pathsep.join(map(str, [
        primus, native_packages, bundle,
        project / "results/training-minicpm-hygon-processor-r2/cpu/runtime-site",
        project / "results/training-vlm-swift-offline-runtime-v1/site",
        project / "results/training-qwen-a68952c-swift-initial-CPU-v1/framework",
    ]))
    checkpoint = Path(plan["checkpoint"])
    cmd = [
        "srun", "--verbose", "--threads=1", f"--jobid={opts.parent}", "--nodes=2", "--ntasks=2", "--ntasks-per-node=1",
        "--gres=dcu:8", "--exact", "--mem=128000M", "--time=45", "--immediate=8", "--kill-on-bad-exit=1",
        f"--nodelist={','.join(nodes)}", f"--job-name={label}", str(app), "exec", "--no-home", "--pwd", "/",
        "--bind", f"{project}:{project}:ro,{output}:{output}:rw,{checkpoint}:{checkpoint}:ro,/opt/hyhal:/opt/hyhal:ro",
        str(container), "/bin/bash", "-c", 'set -e; source /opt/dtk/env.sh; exec "$@"', label,
        "env", "PYTHONNOUSERSITE=1", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "CUDA_DEVICE_MAX_CONNECTIONS=1",
        "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", f"PYTHONPATH={pythonpath}", f"HOME={output}",
        "python3", "-B", "-m", "torch.distributed.run", "--nnodes=2", "--nproc_per_node=8",
        "--rdzv_backend=c10d", f"--rdzv_endpoint={nodes[0]}:{opts.port}", f"--rdzv_id={label}", "--max_restarts=0",
        str(worker), "--qwen-plan", str(plan_path), "--qwen-plan-sha256", opts.plan_sha256,
        *plan["megatron_argv_candidate"],
    ]
    if not opts.execute:
        print(json.dumps({"scope": label, "argv": cmd, "nodes": admission, "validated_cli_step": cli["slurm_step"],
                          "dataset_helper_qualifier": qualifier}))
        return
    output.mkdir(mode=0o700)
    with (output / "intent.json").open("x", encoding="utf-8") as handle:
        json.dump({"scope": label, "argv": cmd, "nodes": admission, "plan_sha256": opts.plan_sha256,
                   "cli_sha256": opts.verified_cli_sha256, "validated_cli_step": cli["slurm_step"],
                   "dataset_helper_qualifier": qualifier, "dataset_qualification_sha256": opts.dataset_qualification_sha256,
                   "utc": datetime.now(timezone.utc).isoformat()}, handle)
        handle.flush()
        os.fsync(handle.fileno())
    with (output / "stdout").open("xb") as stdout, (output / "stderr").open("xb") as stderr:
        result = subprocess.run(cmd, stdout=stdout, stderr=stderr, timeout=45 * 60 + 20)
    print(json.dumps({"scope": label, "returncode": result.returncode, "result_directory": str(output)}))
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
