"""Create bounded static Slurm commands and read Qwen235B native stage evidence."""

from argparse import ArgumentParser
from hashlib import sha256
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

from check_primus_dtk_provider import read_pinned
from launch_glm53_dsa_hip_backward import field_map, slurm
from launch_qwen235b_original_layer_tp4 import store
from launch_qwen235b_original_megatron_rmsnorm_v4 import PRIMUS, accounting, provider_path
from launch_qwen235b_original_megatron_technical import verify_nodes
from primus_qwen235b_hf_partition import layer_bounds, rank_plan
from qwen235b_v4_technical_contract import json_sha, slice_bytes

APP = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
HOST_PYTHON = "/usr/local/python3.12/bin/python3"
PARENT = "1194900"
TRANSPORT_INTENT = "5af32b929995f8ad2d930aff0531f3d2f3e6fa467fd9551fa00c0b1562ebe9c2"
TRANSPORT_PROBE = "ab26a6aea3f3fd3d2a9a019aa03cd3c49b546af264d93145aaea13f29e1841b2"
DTK = "containers/dtk26-sandbox-r1"
TRAINER = "run_qwen235b_local_megatron_sft.py"
CPU = "check_qwen235b_static_scaled_native.py"
MEMORY_MIB = 128000
WORKER_MINUTES = {"startup": 12, "update": 45}
REFERENCE_NODES = tuple("f12r3n" + suffix for suffix in ("02", "04", "05", "06", "07", "08", "12", "13"))
HOLD_FILES = ("user-slurm-node-holds.json", "infiniops-slurm-node-hold.json")


def stage_layout(pp):
    layout = []
    for stage in range(pp):
        start, end = layer_bounds(pp, stage)
        layout.append(("E" if stage == 0 else "") + f"t*{end-start}" + ("L" if stage == pp - 1 else ""))
    return "|".join(layout)


def expected_ranks(plan, index_weights):
    report = []
    union = set()
    for pp_rank in range(plan["pp"]):
        for shard in range(plan["tp"]):
            copies, params = rank_plan(pp=plan["pp"], pp_rank=pp_rank, tp=4, tp_rank=shard,
                ep=4, ep_rank=shard, padded_vocab=plan["padded_vocab"])
            names = {item.source for item in copies}
            union.update(names)
            report.append({"pp_rank": pp_rank, "tp_rank": shard, "ep_rank": shard,
                "layer_range": list(layer_bounds(plan["pp"], pp_rank)),
                "source_bytes": sum(map(slice_bytes, copies)), "rank_tensor_copies": len(copies),
                "destination_parameters": len(params), "source_shards": len({index_weights[key] for key in names})})
    if union != set(index_weights) or len(union) != 36945 or sum(r["source_bytes"] for r in report) != 470487756800:
        raise ValueError("The partition cannot cover the unchanged full BF16 checkpoint")
    return report


def route_interface(ip):
    out = subprocess.check_output(["ip", "-4", "route", "get", str(ip)], text=True, timeout=5)
    match = re.search(r"\bdev\s+([A-Za-z0-9_.-]+)(?:\s|$)", out)
    if not match or match[1] == "lo":
        raise ValueError("No non-loopback host route to the static peer")
    return match[1]


def numeric_host(name):
    address = IPv4Address(socket.getaddrinfo(name, None, socket.AF_INET, socket.SOCK_STREAM)[0][4][0])
    if not address.is_private or address.is_loopback or address.is_link_local or address.is_unspecified:
        raise ValueError("Static launcher requires a private non-loopback numeric address")
    return address


def read_plan(bundle, pin):
    plan = json.loads(read_pinned(bundle / "plan.json", pin))
    n = plan["resources"]["full_nodes"]
    phase = plan["scaled_phase"]
    if (n not in (4, 8) or plan["resources"]["cards"] != n * 8 or plan["pp"] != n * 2
            or plan["scope"] != f"qwen235b-original-{8*n}dcu-static-{phase}-v1"
            or phase not in WORKER_MINUTES or not plan["technical_no_checkpoint"]
            or (plan["tp"], plan["ep"], plan["dp"], plan["resume_step"], plan["train_iterations"],
                plan["global_batch"], plan["micro_batch"], plan["sequence_length"], plan["padded_vocab"])
                != (4, 4, 1, 0, 1, 4, 1, 512, 152064)):
        raise ValueError("Incorrect original scale, frozen dose, or phase")
    read_pinned(bundle / TRAINER, plan["entry_sha256"])
    return plan


def check_nodes(nodes, plan, label):
    if (len(nodes) != plan["resources"]["full_nodes"] or len(set(nodes)) != len(nodes)
            or not set(nodes) <= set(REFERENCE_NODES) or tuple(n for n in REFERENCE_NODES if n in nodes) != nodes):
        raise ValueError("Use exact ordered .4547-verified reference nodes under the same parent")
    props = verify_nodes(PARENT, nodes, label)
    allocation = field_map(slurm("scontrol", "show", "job", "-o", PARENT)[0])
    if (not re.fullmatch(r"\d+M", allocation.get("MinMemoryNode", ""))
            or int(allocation["MinMemoryNode"][:-1]) < MEMORY_MIB
            or any(int(node["slurm_reported_memory_mib"]) < MEMORY_MIB for node in props)):
        raise ValueError("The original 128000 MiB per node admission minimum cannot be satisfied")
    return props


def check_4547(project):
    shared = project / "incoming/llm-dtk-default-group-64dcu-v1"
    read_pinned(shared / "intent.json", TRANSPORT_INTENT)
    read_pinned(shared / "probe.py", TRANSPORT_PROBE)
    row = accounting("1194900.4547")
    if (row["State"], row["ExitCode"], row["JobName%128"]) != ("COMPLETED", "0:0", shared.name):
        raise ValueError("The exact earlier 64-DCU static runtime is not natively complete")
    if set(slurm("scontrol", "show", "hostnames", row["NodeList"])) != set(REFERENCE_NODES):
        raise ValueError("The claimed reference placement differs from accounting")
    witnesses = project / "results" / shared.name
    phases = ("torch_loaded", "process_group_created", "default_barrier_passed", "allreduce_verified")
    for rank in range(64):
        evidence = [json.loads(line) for line in (witnesses / f"rank-{rank:02d}.jsonl").read_bytes().splitlines()]
        if (tuple(item["phase"] for item in evidence) != phases or
                any(item["rank"] != rank for item in evidence) or
                evidence[0]["node"] != REFERENCE_NODES[rank // 8] or
                evidence[0]["local_rank"] != rank % 8 or evidence[0]["world"] != 64 or
                evidence[-1]["ordinal_sum"] != 2080 or evidence[-1]["bf16_result"] != 160 or
                evidence[-1]["payload_bytes"] != 16777216 or len(evidence[-1]["seconds"]) != 3):
            raise ValueError(f"Original .4547 rank {rank} does not close the static runtime reference")
    return row


def validate_manifest(bundle, claim):
    files = claim["files"]
    required = {"plan.json", TRAINER, CPU, Path(__file__).name,
                "qwen235b_v4_technical_contract.py", "qwen235b_frozen_megatron_data.py",
                "qwen235b_megatron_rank_preflight.py", "primus_qwen235b_hf_partition.py",
                "primus_qwen235b_local_tp_lora.py", "check_primus_dtk_provider.py",
                "check_qwen235b_lora_preflight.py", "launch_glm53_dsa_hip_backward.py",
                "launch_qwen235b_original_layer_tp4.py", "launch_qwen235b_original_megatron_rmsnorm_v4.py",
                "launch_qwen235b_original_megatron_technical.py", *HOLD_FILES}
    if not required <= set(files):
        raise ValueError("The immutable static bundle is missing a runtime dependency")
    for name, pin in files.items():
        if Path(name).name != name:
            raise ValueError("Bundle members must be explicit leaf names")
        read_pinned(bundle / name, pin)
    for name in HOLD_FILES:
        hold = json.loads(read_pinned(bundle / name, files[name]))
        if hold["state"] != "RELEASED_BY_USER" and set(hold["nodes"]) & set(claim["nodes"]):
            raise ValueError(f"The selected nodes overlap an active reservation from {name}")


def node_command(claim_path, claim_pin, out, mode):
    claim = json.loads(read_pinned(claim_path, claim_pin))
    bundle = claim_path.resolve(strict=True).parent
    plan = read_plan(bundle, claim["files"]["plan.json"])
    project = Path(plan["shared_root"])
    provider = project / "incoming/qwen235b-megatron-local-rmsnorm-sp-v1/provider"
    nodes = tuple(claim["nodes"])
    ordinal = int(os.environ["SLURM_NODEID"])
    label = os.environ["SLURMD_NODENAME"]
    if (not 0 <= ordinal < len(nodes) or nodes[ordinal] != label
            or os.environ["SLURM_JOB_ID"] != PARENT or int(os.environ["SLURM_NTASKS"]) != len(nodes)):
        raise ValueError("Unexpected static Slurm placement")
    master = numeric_host(nodes[0])
    peer = numeric_host(nodes[1]) if ordinal == 0 else master
    interface = route_interface(peer)
    port = int(claim["port"])
    if ordinal == 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((str(master), port))
    if mode == "cpu":
        from launch_qwen235b_original_layer_tp4 import physical
        physical(port, label)
    store(out / f"node-{ordinal:02d}.json", {"node": label, "node_rank": ordinal, "interface": interface,
        "master_sha256": sha256(str(master).encode()).hexdigest(), "claim_sha256": claim_pin,
        "step": PARENT + "." + os.environ["SLURM_STEP_ID"], "mode": mode})
    py_path = ":".join(str(p) for p in (project / PRIMUS, provider, bundle,
        project / "results/training-minicpm-hygon-processor-r2/cpu/runtime-site",
        project / "results/training-vlm-swift-offline-runtime-v1/site",
        project / "results/training-qwen-a68952c-swift-initial-CPU-v1/framework"))
    args = [
        APP, "exec", *(["--rocm"] if mode == "gpu" else []), "--no-home", "--pwd", "/",
        "--no-mount", "hostfs,cwd,bind-paths", "--bind",
        f"{project}:{project}:ro,{plan['checkpoint']}:{plan['checkpoint']}:ro,{out}:{out}:rw,/opt/hyhal:/opt/hyhal:ro",
        str(project / DTK), "/bin/bash", "-c", 'set -e; source /opt/dtk/env.sh; exec "$@"',
        "qwen235b-static-rank", "env", f"NCCL_SOCKET_IFNAME={interface}", f"GLOO_SOCKET_IFNAME={interface}",
        "NCCL_ASYNC_ERROR_HANDLING=1", "TORCH_NCCL_ASYNC_ERROR_HANDLING=1", "OMP_NUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1", "PYTHONNOUSERSITE=1", "CUDA_DEVICE_MAX_CONNECTIONS=1", "HF_HUB_OFFLINE=1",
        "TRANSFORMERS_OFFLINE=1", f"PYTHONPATH={py_path}", f"HOME={out}",
    ]
    if mode == "cpu":
        return args + ["HIP_VISIBLE_DEVICES=", "ROCR_VISIBLE_DEVICES=", "CUDA_VISIBLE_DEVICES=",
            "/usr/bin/python3", "-B", str(bundle / CPU), "--plan", str(bundle / "plan.json"),
            "--plan-sha256", claim["files"]["plan.json"], "--provider", str(provider),
            "--parent", PARENT, "--nodes", *nodes, "--port", str(port)]
    return args + ["/usr/bin/python3", "-B", "-m", "torch.distributed.run",
        "--nnodes", str(len(nodes)), "--nproc_per_node", "8", "--node_rank", str(ordinal),
        "--master_addr", str(master), "--master_port", str(port), "--max_restarts", "0",
        str(bundle / TRAINER), "--qwen-plan", str(bundle / "plan.json"),
        "--qwen-plan-sha256", claim["files"]["plan.json"], *plan["megatron_argv_candidate"]]


def srun_command(claim_path, pin, plan, claim, out, mode):
    nodes = tuple(claim["nodes"])
    label = plan["scope"] + ("-cpu" if mode == "cpu" else "")
    guards = check_nodes(nodes, plan, label)
    minutes = 4 if mode == "cpu" else WORKER_MINUTES[plan["scaled_phase"]]
    argv = ["srun", "--threads=1", "--verbose", f"--jobid={PARENT}", f"--job-name={label}",
        f"--nodes={len(nodes)}", f"--ntasks={len(nodes)}", "--ntasks-per-node=1",
        f"--nodelist={','.join(nodes)}", "--exact", "--immediate=15", "--kill-on-bad-exit=1",
        "--gres=none" if mode == "cpu" else "--gres=dcu:8",
        "--mem=8192M" if mode == "cpu" else f"--mem={MEMORY_MIB}M",
        f"--time={minutes}", f"--output={out}/worker-%N.stdout", f"--error={out}/worker-%N.stderr",
        HOST_PYTHON, "-B", str(claim_path.parent / Path(__file__).name),
        "node", str(claim_path), pin, mode, str(out)]
    return argv, guards, minutes


def terminal(step, label, nodes, cards):
    row = accounting(step)
    alloc = row["AllocTRES%1024"]
    gpu = next((int(match[1]) for value in alloc.split(",")
        if (match := re.fullmatch(r"gres/dcu=(\d+)", value))), 0)
    if (row["JobName%128"], row["State"], row["ExitCode"], gpu) != (label, "COMPLETED", "0:0", cards):
        raise ValueError("Exact native C0 and card-count evidence is required")
    if set(slurm("scontrol", "show", "hostnames", row["NodeList"])) != set(nodes):
        raise ValueError("Native terminal uses the wrong worker nodes")
    return row


def cpu_result(out, claim, pin, plan, step, *, fresh=False):
    nodes = tuple(claim["nodes"])
    accounting_row = terminal(step, plan["scope"] + "-cpu", nodes, 0)
    expected = claim["files"]["plan.json"]
    records = []
    for ordinal, name in enumerate(nodes):
        witness = out / f"node-{ordinal:02d}.json"
        route = json.loads(witness.read_bytes())
        if fresh and not 0 <= time.time() - witness.stat().st_mtime <= 900:
            raise ValueError("The shared native CPU snapshot is too old for a new GPU launch")
        lines = [json.loads(line) for line in (out / f"worker-{name}.stdout").read_text().splitlines()
                 if line.startswith("{")]
        physical, native = [r for r in lines if "cards" in r], [r for r in lines if r.get("zero_gres_dtk")]
        if len(physical) != 1 or len(native) != 1:
            raise ValueError("Per-node physical and native CPU evidence must each be present once")
        witnessed, checked = physical[0], native[0]
        if (route["claim_sha256"] != pin or route["mode"] != "cpu" or route["step"] != step
                or route["node"] != name or route["node_rank"] != ordinal
                or witnessed["node"] != name or len(witnessed["cards"]) != 8 or witnessed["kfd_device_processes"]
                or witnessed["host_mem_available_mib"] < MEMORY_MIB or checked["node"] != name
                or checked["rank"] != ordinal or checked["slurm_step"] != step or checked["plan_sha256"] != expected
                or checked["argv_sha256"] != json_sha(plan["megatron_argv_candidate"])
                or checked["checkpoint_payload_bytes_read"] != 0 or checked["whole_model_optimizer_updates"] != 0):
            raise ValueError("Native CPU proof does not bind the exact proposed placement and original model")
        records.append({"node": name, "route": route, "native": checked})
    first = records[0]["native"]
    for item in records:
        if any(item["native"][key] != first[key] for key in ("shard_identity_sha256", "data", "rank_copy_plan", "argv_sha256")):
            raise ValueError("A selected host has inconsistent shared checkpoint or data bytes")
        if item["route"]["master_sha256"] != records[0]["route"]["master_sha256"]:
            raise ValueError("Hosts did not resolve the same numeric master")
    return {"step": step, "accounting": accounting_row, "nodes": records, "claim_sha256": pin, "plan_sha256": expected}


def startup_result(out, claim, pin, plan, step):
    if plan["scaled_phase"] != "startup":
        raise ValueError("Before-load proof requires the exact startup plan")
    cards, nodes = plan["resources"]["cards"], tuple(claim["nodes"])
    accounting_row = terminal(step, plan["scope"], nodes, cards)
    seen = set()
    hashes = {}
    for rank in range(cards):
        path = out / "ranks" / f"rank-{rank:04d}.json"
        raw = path.read_bytes()
        value = json.loads(raw)
        topology = value["native_topology"]
        shard = (value["pipeline_rank"], value["tensor_rank"], value["expert_rank"])
        if (value["slurm_step"] != step or value["plan_sha256"] != claim["files"]["plan.json"]
                or value["provider_started"] is not False or value["checkpoint_written"] is not False
                or value["optimizer_updates"] != 0 or value["original_tensor_payload_bytes_read"] != 0
                or topology["rank"] != rank or topology["world"] != cards or topology["device"] != rank % 8
                or topology["host"].split(".")[0] != nodes[rank // 8] or topology["backend"] != "nccl"
                or not topology["pipeline_spans_hosts"] or
                {k: len(v) for k, v in topology["groups"].items()} != {"tensor":4, "pipeline":plan["pp"], "expert":4}
                or value["layer_range"] != list(layer_bounds(plan["pp"], shard[0]))):
            raise ValueError(f"Rank {rank} lacks a valid before-load native checkpoint")
        if shard[1] != shard[2] or shard in seen:
            raise ValueError("Native TP/EP shards do not align with the original range copy plan")
        seen.add(shard)
        hashes[path.name] = sha256(raw).hexdigest()
    if seen != {(stage, tp, tp) for stage in range(plan["pp"]) for tp in range(4)}:
        raise ValueError("The rank receipts miss an original Qwen layer or expert partition")
    if list((out / "ranks").glob("*-update.json")):
        raise ValueError("Before-load scope unexpectedly contains optimizer updates")
    return {"step": step, "accounting": accounting_row, "claim_sha256": pin,
        "plan_sha256": claim["files"]["plan.json"], "rank_sha256": hashes,
        "cpu_transport_reused_from": "1194900.4547", "original_tensor_payload_bytes_read": 0,
        "optimizer_updates": 0, "whole_model_training_qualified": False}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("cpu-command", "gpu-command", "node", "cpu-result", "startup-result"))
    p.add_argument("claim", type=Path)
    p.add_argument("pin")
    p.add_argument("value", nargs="?")
    p.add_argument("path", nargs="?", type=Path)
    a = p.parse_args()
    path = a.claim.resolve(strict=True)
    if a.action == "node":
        raise SystemExit(subprocess.call(node_command(path, a.pin, a.path, a.value)))
    claim = json.loads(read_pinned(path, a.pin))
    validate_manifest(path.parent, claim)
    plan = read_plan(path.parent, claim["files"]["plan.json"])
    project = Path(plan["shared_root"])
    if path.parent != project / "incoming" / plan["scope"] or claim["scope"] != plan["scope"]:
        raise ValueError("Use the exact immutable phase bundle")
    if not 1024 <= claim["port"] <= 65535:
        raise ValueError("Invalid fixed static TCP port")
    root = project / "results" / plan["scope"]
    if a.action == "cpu-result":
        result = cpu_result(root.with_name(root.name + "-cpu"), claim, a.pin, plan, a.value)
    elif a.action == "startup-result":
        result = startup_result(root, claim, a.pin, plan, a.value)
    else:
        check_4547(project)
        provider_path(project)
        if a.action == "cpu-command":
            root = root.with_name(root.name + "-cpu")
        elif not a.value:
            raise ValueError("A GPU command requires the original completed CPU preflight step")
        else:
            cpu_result(root.with_name(root.name + "-cpu"), claim, a.pin, plan, a.value, fresh=True)
            if plan["scaled_phase"] == "update":
                if not claim.get("startup_claim_sha256") or not claim.get("startup_step"):
                    raise ValueError("Full update requires its actual exact native startup proof")
                startup_claim = path.with_name("startup-claim.json")
                prior = json.loads(read_pinned(startup_claim, claim["startup_claim_sha256"]))
                prior_dir = project / "incoming" / prior["scope"]
                prior_path = prior_dir / "claim.json"
                read_pinned(prior_path, claim["startup_claim_sha256"])
                prior_plan = read_plan(prior_dir, prior["files"]["plan.json"])
                if prior["nodes"] != claim["nodes"] or prior_plan["pp"] != plan["pp"]:
                    raise ValueError("The full-update scope changes the verified startup layout")
                if prior_plan["megatron_argv_candidate"] != plan["megatron_argv_candidate"]:
                    raise ValueError("The full update changes the exact tested Megatron args")
                startup_result(project / "results" / prior["scope"], prior, claim["startup_claim_sha256"],
                    prior_plan, claim["startup_step"])
        if root.exists():
            raise ValueError("The approved exact phase already has a result or an unresolved original intent")
        argv, placement, minutes = srun_command(path, a.pin, plan, claim, root, a.action.split("-")[0])
        result = {"argv": argv, "scope": plan["scope"], "placement": placement, "minutes": minutes,
            "result_directory": str(root), "claim_sha256": a.pin,
            "controller_requirements": ["Use fresh hold and GPU overlap evidence, atomically mkdir once",
                "Write exclusive intent. Create ranks/ for GPU only. Execute argv exactly once and keep terminal."]}
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
