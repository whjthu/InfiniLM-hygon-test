"""Independently audit native 32/64-DCU original Qwen weight copies and a real one-update scope."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re

from check_primus_dtk_provider import read_pinned
from launch_glm53_dsa_hip_backward import slurm
from launch_qwen235b_original_layer_tp4 import store
from launch_qwen235b_original_megatron_rmsnorm_v4 import accounting
from qwen235b_static_scaled_native import PARENT, expected_ranks, read_plan, validate_manifest
from qwen235b_v4_technical_contract import frozen_rows
from read_qwen235b_full_megatron_v4 import step_loss
from read_qwen235b_technical_rank_results import read_records

ACTIVE = ("RUNNING", "PENDING", "CONFIGURING", "COMPLETING", "SUSPENDED")


def audit(output, claim, plan, step):
    if plan["scaled_phase"] != "update" or output.name != plan["scope"] or not re.fullmatch(PARENT + r"\.\d+", step):
        raise ValueError("Expected an exact new whole-model update and its numbered native Slurm step")
    row = accounting(step)
    if row["JobName%128"] != plan["scope"] or row["State"] in ACTIVE:
        raise ValueError("Require terminal accounting for the exact whole-model scope")
    cards = plan["resources"]["cards"]
    nodes = claim["nodes"]
    if f"gres/dcu={cards}" not in row["AllocTRES%1024"].split(",") or set(
            slurm("scontrol", "show", "hostnames", row["NodeList"])) != set(nodes):
        raise ValueError("Original actual GPU size or placement differs")
    index = json.loads(read_pinned(Path(plan["checkpoint"]) / "model.safetensors.index.json", plan["index_sha256"]))
    keys = ("pp_rank", "tp_rank", "ep_rank")
    expected = {tuple(part[k] for k in keys): part for part in expected_ranks(plan, index["weight_map"])}
    data = frozen_rows(plan)
    prefix = [{k: item[k] for k in ("offset", "payload_row_sha256")} for item in data["first_update_rows"]]
    loads, load_missing = read_records(output / "ranks", cards, "")
    updates, update_missing = read_records(output / "ranks", cards, "-update")
    diagnostics = []
    covered = set()
    total = 0
    floor = plan["min_free_device_bytes"]
    before_load = {}
    for rank in range(cards):
        path = output / "ranks" / f"before-load-rank-{rank:04d}.json"
        if not path.is_file():
            diagnostics.append([rank, "original_provider_before_load_receipt_missing"])
            continue
        raw = path.read_bytes()
        if len(raw) > 1 << 20:
            raise ValueError("Unexpected provider-before-load receipt size")
        entry = json.loads(raw)
        topo = entry["native_topology"]
        if (entry["rank"] != rank or entry["slurm_step"] != step or entry["plan_sha256"] != claim["files"]["plan.json"]
                or entry["model_constructed"] is not False or entry["cfg_model_present"] is not False
                or entry["original_tensor_payload_bytes_read"] != 0 or entry["optimizer_updates"] != 0
                or entry["memory_before_provider"]["free_device_bytes"] < floor or topo["rank"] != rank
                or topo["world"] != cards or topo["backend"] != "nccl" or not topo["pipeline_spans_hosts"]):
            diagnostics.append([rank, "original_provider_before_load_evidence_invalid"])
        else:
            before_load[str(rank)] = sha256(raw).hexdigest()
    for load in loads:
        rank, evidence = load["rank"], load["body"]
        key = tuple(evidence[k] for k in keys)
        part = expected.get(key)
        topo = evidence["native_topology"]
        total += evidence["copied_tensor_bytes"]
        if (part is None or key in covered or topo["rank"] != rank or topo["world"] != cards
                or topo["backend"] != "nccl" or topo["hip"] != "6.3.26113" or not topo["pipeline_spans_hosts"]
                or topo["host"].split(".")[0] != nodes[rank // 8] or topo["device"] != rank % 8
                or [len(topo["groups"][k]) for k in ("tensor", "pipeline", "expert")] != [4, plan["pp"], 4]
                or evidence["layer_range"] != part["layer_range"] or evidence["copied_tensor_bytes"] != part["source_bytes"]
                or evidence["rank_tensor_copies"] != part["rank_tensor_copies"] or evidence["shards_opened"] != part["source_shards"]
                or evidence["memory_after_weight_load_and_lora"]["free_device_bytes"] < floor):
            diagnostics.append([rank, "rank_original_weight_or_topology_differs"])
        else:
            covered.add(key)
    witnesses = []
    for update in updates:
        rank, evidence = update["rank"], update["body"]
        accessed = evidence["training_rows_actually_accessed"]
        if (evidence["rank"] != rank or evidence["original_model"] != "Qwen3-235B-A22B-Instruct-2507"
                or evidence["frozen_norm_unchanged"] is not True or evidence["checkpoint_written"] is not False
                or not any(evidence["updated_B_parameter_nonzeros"].values())
                or any(type(v) is not int or v < 0 for v in evidence["updated_B_parameter_nonzeros"].values())
                or (accessed and accessed != prefix)
                or evidence["memory_after_update"]["free_device_bytes"] < floor):
            diagnostics.append([rank, "rank_adapter_update_invalid"])
        if accessed == prefix:
            witnesses.append(rank)
    if 0 not in witnesses:
        diagnostics.append([0, "rank_zero_missing_exact_four_row_accesses"])
    log_hashes = {}
    logs = []
    for node in nodes:
        log = output / f"worker-{node}.stdout"
        if not log.is_file():
            diagnostics.append([node, "native_worker_stdout_missing"])
            continue
        raw = log.read_bytes()
        if len(raw) > 16 << 20:
            raise ValueError(f"Unexpected size of original native stdout: {log.name}")
        log_hashes[log.name] = sha256(raw).hexdigest()
        logs.append(raw)
    loss = None
    try:
        loss = step_loss(b"\n".join(logs))
    except (ValueError, TypeError) as exc:
        diagnostics.append(["loss", str(exc)])
    if total != 470487756800 or covered != set(expected):
        diagnostics.append(["global", "original_weight_coverage_incomplete"])
    passed = (row["State"] == "COMPLETED" and row["ExitCode"] == "0:0"
              and not load_missing and not update_missing and not diagnostics)
    return {"step": step, "accounting": row, "passed": passed, "confirmed_real_updates": int(passed),
        "planned_ranks": cards, "original_weight_copy_bytes_observed": total, "valid_loaded_ranks": len(covered),
        "original_sample_access_ranks": witnesses, "data_receipt_sha256": plan["data_receipt_sha256"],
        "native_optimizer_loss": loss, "load_missing": load_missing, "update_missing": update_missing,
        "diagnostics": diagnostics, "checkpoint_written": False if passed else None,
        "before_load_sha256": before_load,
        "load_sha256": {str(item["rank"]): item["sha256"] for item in loads},
        "update_sha256": {str(item["rank"]): item["sha256"] for item in updates},
        "worker_stdout_sha256": log_hashes, "formal_training_or_effect_eligible": False}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--claim", type=Path, required=True)
    cli.add_argument("--claim-sha256", required=True)
    cli.add_argument("--step", required=True)
    cli.add_argument("--receipt", type=Path, required=True)
    args = cli.parse_args()
    claim = json.loads(read_pinned(args.claim, args.claim_sha256))
    bundle = args.claim.resolve(strict=True).parent
    validate_manifest(bundle, claim)
    plan = read_plan(bundle, claim["files"]["plan.json"])
    root = Path(plan["shared_root"])
    output = root / "results" / plan["scope"]
    if bundle != root / "incoming" / plan["scope"] or not args.receipt.resolve().is_relative_to(output):
        raise ValueError("Place independent audit in the exact native output scope")
    result = audit(output, claim, plan, args.step)
    store(args.receipt, result)
    print(json.dumps({key: result[key] for key in ("step", "passed", "confirmed_real_updates")}))
