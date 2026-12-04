"""Measure exact original GLM-5.3 kernel-ready raw weight residency on 64 DCUs."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic


FLOOR_BYTES = 8 << 30
WORLD, DEVICES_PER_NODE = 64, 8
REVISION = "abf42e6c0e53bc29a875511301e7b7fcd220315b"
SNAPSHOT_SHA = "046b841b0cc7942f76e0515da9581861e98d54bf41725a874b9a7846bc78435b"


def read(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError(f"Original rank-plan member differs: {path.name}")
    return json.loads(raw)


def store(path, value):
    with path.open("x",encoding="utf-8") as f:
        json.dump(value,f,sort_keys=True,allow_nan=False)
        f.write("\n")


def initialize(torch,hosts):
    dist=torch.distributed
    rank=int(os.environ["RANK"])
    local=int(os.environ["LOCAL_RANK"])
    if (int(os.environ["WORLD_SIZE"])!=WORLD or int(os.environ["LOCAL_WORLD_SIZE"])!=DEVICES_PER_NODE
            or not 0<=rank<WORLD or local!=rank%DEVICES_PER_NODE
            or hosts[rank//DEVICES_PER_NODE]!=os.environ["SLURMD_NODENAME"]
            or torch.cuda.device_count()!=DEVICES_PER_NODE or torch.version.hip!="6.3.26113" or torch.version.cuda
            or not os.environ["SLURM_STEP_ID"].isdecimal()):
        raise ValueError("Require exactly the admitted 64 real Hygon coordinates")
    device=torch.device("cuda",local)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl",device_id=device,timeout=timedelta(minutes=70))
    probe=torch.tensor(rank,device=device)
    dist.all_reduce(probe)
    if probe.item()!=2016:
        raise ValueError("RCCL preflight did not establish all 64 coordinates")
    return rank,local,device


def check_free(torch, device):
    free,total=torch.cuda.mem_get_info(device)
    if free < FLOOR_BYTES:
        raise ValueError(f"Actual device headroom {free} bytes is below the 8 GiB floor")
    return free,total


def materialize(torch, source, snapshot, entries, device, rank, out):
    from safetensors import safe_open

    groups=defaultdict(list)
    for item in entries:
        groups[item["shard"]].append(item)
    loaded={}
    before,total=check_free(torch,device)
    minimum=before
    torch.cuda.reset_peak_memory_stats(device)
    t0=monotonic()
    counts=defaultdict(int)
    for ordinal,(filename,group) in enumerate(sorted(groups.items()),1):
        p=source/filename
        shard = snapshot["shards"][filename]
        if p.is_symlink() or p.parent!=source or p.stat().st_size!=shard["bytes"]:
            raise ValueError("Missing or changed snapshot member")
        with safe_open(p,framework="pt",device="cpu") as s:
            for row in group:
                key=row["name"]
                tensor=s.get_tensor(key)
                if (key in loaded or list(tensor.shape)!=row["shape"]
                        or tensor.numel()*tensor.element_size()!=row["bytes"]
                        or tensor.dtype not in (torch.bfloat16,torch.float32)):
                    raise ValueError(f"Actual tensor pointer, shape or storage differs: {key}")
                weight=tensor.to(device)
                if not weight.is_cuda or weight.dtype!=tensor.dtype or weight.requires_grad:
                    raise ValueError("Frozen raw residency failed to preserve dtype and placement")
                # Verify the device copy on deterministic endpoints. Original
                # whole-object SHA validation is separately recorded by the archive.
                a=tensor.reshape(-1)
                b=weight.reshape(-1)
                ix=[0,len(a)//2,len(a)-1]
                if not torch.equal(a[ix].view(torch.uint8),b[ix].cpu().view(torch.uint8)):
                    raise ValueError(f"Actual device transfer changed sampled tensor bytes: {key}")
                loaded[key]=weight
                counts[str(tensor.dtype)]+=row["bytes"]
        minimum=min(minimum,check_free(torch,device)[0])
        if ordinal%16==0 or ordinal==len(groups):
            with (out/f"rank{rank:02d}-load-progress.jsonl").open("a",encoding="utf-8") as f:
                f.write(json.dumps({"closed_shards":ordinal,"planned_shards":len(groups),"materialized_tensors":len(loaded),
                                    "actual_resident_bytes":sum(counts.values()),"dcu_free_min_bytes":minimum})+"\n")
    torch.cuda.synchronize(device)
    free,_=check_free(torch,device)
    observation={"ranks_shards":len(groups),"tensors":len(loaded),"bytes_by_dtype":dict(counts),
                 "resident_bytes":sum(counts.values()),"total_dcu_bytes":total,"free_before_bytes":before,
                 "free_after_bytes":free,"free_min_sample_bytes":min(free,minimum),
                 "peak_allocated_bytes":torch.cuda.max_memory_allocated(device),
                 "peak_reserved_bytes":torch.cuda.max_memory_reserved(device),
                 "elapsed_seconds":monotonic()-t0}
    return loaded,observation


def main():
    import torch

    cli=ArgumentParser(description=__doc__)
    for name in ("model","plan","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--plan-sha",required=True)
    cli.add_argument("--hosts",nargs=8,required=True)
    a=cli.parse_args()
    model=a.model.resolve(strict=True)
    plan=a.plan.resolve(strict=True)
    output=a.output.resolve(strict=True)
    if model.name!=REVISION or len(set(a.hosts))!=8 or not output.is_dir():
        raise ValueError("Original model and unique reserved output must use the exact project scope")
    snapshot=read(model/"snapshot-manifest.json",SNAPSHOT_SHA)
    spec=read(plan/"manifest.json",a.plan_sha)
    if (spec["atomic_snapshot_sha256"]!=SNAPSHOT_SHA or spec["logical_tensors"]!=59585
            or spec["global_mtp_members"]!=791 or len(spec["ranks"])!=WORLD):
        raise ValueError("Cannot load an incomplete rank map or a surrogate model")
    rank,local,device=initialize(torch,a.hosts)
    dist=torch.distributed
    try:
        record=spec["ranks"][rank]
        if (record["rank"],record["pipeline"],record["expert_rank"])!=(rank,rank//32,rank%32):
            raise ValueError("The frozen rank map does not own this process coordinate")
        entries=[]
        for part in ("replicated","routed"):
            metadata=record[part]
            entries.extend(read(plan/metadata["path"],metadata["sha256"]))
        if sum(x["bytes"] for x in entries)!=record["raw_bytes"]:
            raise ValueError("Actual raw-vs-projected source byte denominator differs")
        loaded,report=materialize(torch,model,snapshot,entries,device,rank,output)
        own={"rank":rank,"host":a.hosts[rank//8],"local_dcu":local,"pipeline":rank//32,"expert_rank":rank%32,
             "original_mtp_members":record["mtp_tensors"],**report}
        store(output/f"rank{rank:02d}-load.json",own)
        all_ranks=[None]*WORLD
        dist.all_gather_object(all_ranks,own)
        if len(loaded)!=len(entries) or [x["rank"] for x in all_ranks]!=list(range(WORLD)):
            raise ValueError("The whole original tensor placement was not simultaneously resident")
        if rank==0:
            store(output/"terminal.json",{"state":"RAW_ORIGINAL_RESIDENCY_VERIFIED","slurm":os.environ["SLURM_JOB_ID"]+"."+os.environ["SLURM_STEP_ID"],
                  "heads":{"tensors":59585,"original_mtp_members":791},"all_ranks":all_ranks,
                  "device_allocation_count":WORLD,"no_model_forward_or_updates":True,
                  "minimum_rank_free_bytes":min(x["free_min_sample_bytes"] for x in all_ranks)})
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
