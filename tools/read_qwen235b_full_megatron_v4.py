"""Independently reject incomplete or load-only 16-rank Qwen235B technical jobs."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

from check_primus_dtk_provider import read_pinned
from launch_qwen235b_original_megatron_rmsnorm_v4 import NODES, PARENT, accounting
from qwen235b_v4_technical_contract import SCOPE, expected_ranks, frozen_rows
from read_qwen235b_technical_rank_results import read_records


def step_loss(log):
    text = log.decode("utf-8", errors="replace")
    lines = [line for line in text.splitlines() if re.search(r"\biteration\s+1\s*/\s*1\b", line, re.I)]
    if len(lines) != 1:
        raise ValueError("Expected exactly one native optimizer iteration in the original log")
    line = lines[0]
    loss = re.search(r"\blm loss\s*:\s*([^\s|]+)", line, re.I)
    consumed = re.search(r"\bconsumed samples\s*:\s*(\d+)", line, re.I)
    skipped = re.search(r"\bnumber of skipped iterations\s*:\s*(\d+)", line, re.I)
    if not (loss and consumed and skipped and int(consumed[1]) == 4 and int(skipped[1]) == 0
            and isfinite(float(loss[1]))):
        raise ValueError("The logged optimizer update has no finite four-example no-skip evidence")
    return {"loss": float(loss[1]), "consumed": 4, "skipped": 0}


def collect(output, plan, handle):
    if output.name != SCOPE or not re.fullmatch(r"1194900\.\d+", handle):
        raise ValueError("Require the exact new whole-model result scope and Slurm step")
    row = accounting(handle)
    if row["JobName%128"] != SCOPE or row["State"] in {"RUNNING", "PENDING", "CONFIGURING", "COMPLETING", "SUSPENDED"}:
        raise ValueError("Wait for native terminal accounting on this exact original job")
    from launch_glm53_dsa_hip_backward import slurm
    if tuple(slurm("scontrol","show","hostnames",row["NodeList"])) != NODES or "gres/dcu=16" not in row["AllocTRES%1024"].split(","):
        raise ValueError("Actual topology differs from the exact whole-model scope")
    check = plan["checkpoint"]
    checkpoint = Path(check)
    index = json.loads(read_pinned(checkpoint/"model.safetensors.index.json",plan["index_sha256"]))
    legal = {(stage["pp_rank"], stage["tp_rank"], stage["ep_rank"]):stage
             for stage in expected_ranks(plan,index["weight_map"])}
    data = frozen_rows(plan)
    prefix = [{k:r[k] for k in ("offset","payload_row_sha256")} for r in data["first_update_rows"]]
    loads, load_missing = read_records(output/"ranks",16,"")
    updates, update_missing = read_records(output/"ranks",16,"-update")
    seen=set()
    placements=set()
    diagnostics=[]
    for item in loads:
        rank=item["rank"]
        entry=item["body"]
        key=tuple(entry[k] for k in ("pp_rank","tp_rank","ep_rank"))
        topo=entry["native_topology"]
        stage=legal.get(key)
        if (stage is None or key in seen or topo["rank"] != rank or topo["world"] != 16 or topo["backend"] != "nccl"
                or topo["hip"] != "6.3.26113" or not topo["pipeline_spans_hosts"]
                or [len(topo["groups"][n]) for n in ("tensor","pipeline","expert")] != [4,4,4]
                or entry["layer_range"]!=stage["layer_range"] or entry["copied_tensor_bytes"]!=stage["source_bytes"]
                or entry["rank_tensor_copies"]!=stage["rank_tensor_copies"]
                or entry["shards_opened"]!=stage["source_shards"]
                or entry["memory_after_weight_load_and_lora"]["free_device_bytes"] < plan["min_free_device_bytes"]):
            diagnostics.append([rank,"original_rank_weight_or_topology_differs"])
            continue
        seen.add(key)
        placements.add((topo["host"].split(".")[0],topo["device"]))
    accessed=[]
    for item in updates:
        rank=item["rank"]
        entry=item["body"]
        sample=entry["training_rows_actually_accessed"]
        if (entry["rank"]!=rank or not entry["frozen_norm_unchanged"] or entry["checkpoint_written"]
            or not any(entry["updated_B_parameter_nonzeros"].values()) or (sample and sample!=prefix)
            or entry["memory_after_update"]["free_device_bytes"]<plan["min_free_device_bytes"]):
            diagnostics.append([rank,"invalid_real_adapter_update"])
        if sample==prefix:
            accessed.append(rank)
    # The first global rank drives the first PP stage's unshuffled single loader.
    if 0 not in accessed:
        diagnostics.append([0,"missing_actual_four_frozen_GSM8K_rows"])
    log=(output/"stdout").read_bytes()
    loss=None
    try:
        loss=step_loss(log)
    except (ValueError,TypeError) as exc:
        diagnostics.append(["stdout",str(exc)])
    passed=(row["State"]=="COMPLETED" and row["ExitCode"]=="0:0" and not load_missing and not update_missing
            and not diagnostics and len(seen)==16 and placements=={(node,d) for node in NODES for d in range(8)})
    return {"native":row,"step":handle,"passed":passed,"validated_loaded_ranks":len(seen),
            "load_missing":load_missing,"update_missing":update_missing,"diagnostics":diagnostics,
            "actual_rows_witness_ranks":accessed,"data_receipt_sha256":plan["data_receipt_sha256"],
            "native_loss":loss,"confirmed_updates":int(passed),"original_16_rank_checkpoint_slices":sum(
                item["body"]["copied_tensor_bytes"] for item in loads),
            "load_sha256":{str(item["rank"]):item["sha256"] for item in loads},
            "update_sha256":{str(item["rank"]):item["sha256"] for item in updates},"stdout_sha256":sha256(log).hexdigest(),
            "planned_parent":PARENT}


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--plan",type=Path,required=True)
    ap.add_argument("--plan-sha256",required=True)
    ap.add_argument("--step",required=True)
    ap.add_argument("--receipt",type=Path,required=True)
    args=ap.parse_args()
    doc=collect(args.output,json.loads(read_pinned(args.plan,args.plan_sha256)),args.step)
    with args.receipt.open("x",encoding="utf-8") as f:
        json.dump(doc,f,sort_keys=True,allow_nan=False)
        f.write("\n")
    print(json.dumps(doc,sort_keys=True))
