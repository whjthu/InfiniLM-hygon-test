"""Measure GLM-5.3 per-rank raw storage from all original safetensors headers."""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import re
import struct

from glm53_indexshare_pipeline import EDGE_KEYS, TENSOR_KEY, inspect_source


REVISION = "abf42e6c0e53bc29a875511301e7b7fcd220315b"
CAPACITY = 68702699520
DTYPE_BYTES = {"BF16":2, "F32":4, "I64":8, "I32":4, "I16":2, "I8":1, "U8":1, "BOOL":1}
EXPERT_KEY = re.compile(r"(?:^|\.)experts\.(\d+)\.")
ADAPTER_TARGETS = {"self_attn.q_b_proj.weight", "self_attn.o_proj.weight"}
LAYOUTS = {32:(2,4,8),64:(2,4,8),128:(4,8)}


def read_json(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Original JSON pin differs: {path.name}")
    return json.loads(raw)


def tensors(snapshot, roster, mapping):
    expected = {name for name in mapping}
    found = {}
    dtypes = Counter()
    for filename,cat in roster.items():
        item = snapshot / filename
        with item.open("rb") as f:
            (length,) = struct.unpack("<Q",f.read(8))
            if not 0 < length <= 16*(1<<20):
                raise ValueError("Unreasonable original safetensors header length")
            head = f.read(length)
        if len(head) != length or item.stat().st_size != cat["bytes"]:
            raise ValueError("An original catalog shard is absent or has a changed length")
        describing = json.loads(head)
        intervals = []
        for key,tensor in describing.items():
            if key == "__metadata__":
                continue
            if key not in expected or key in found or mapping[key] != filename:
                raise ValueError(f"Original tensor ownership differs: {key}")
            a,b = tensor["data_offsets"]
            shape = tuple(tensor["shape"])
            size = b-a
            if a<0 or size<=0 or size != DTYPE_BYTES[tensor["dtype"]]*prod(shape):
                raise ValueError(f"Invalid original safetensors descriptor: {key}")
            found[key] = (shape,size)
            dtypes[tensor["dtype"]] += size
            intervals.append((a,b))
        end = 0
        for lo,hi in sorted(intervals):
            if lo != end:
                raise ValueError("Original safetensors gaps or overlaps violate the audit")
            end = hi
        if item.stat().st_size != length+8+end:
            raise ValueError("Actual shard size is inconsistent with its metadata ranges")
    if set(found) != expected or sum(dtypes.values()) != 1506659919872:
        raise ValueError("Original complete 59585-tensor BF16 index or expected payload differs")
    return found, dict(dtypes)


def span_costs(config, shape_bytes, experts):
    depth = config["num_hidden_layers"]
    expert_count = config["n_routed_experts"]
    if expert_count % experts:
        raise ValueError("Require equally sized contiguous expert-owner groups")
    per_rank = expert_count // experts
    storage = [[0]*experts for _ in range(depth+1)]
    replicated = [0]*(depth+1)
    adaptation = [0]*(depth+1)
    for key,(shape,size) in shape_bytes.items():
        layer = TENSOR_KEY.fullmatch(key)
        if not layer:
            if key not in EDGE_KEYS:
                raise ValueError("Unregistered input/head weight")
            continue
        index = int(layer[1])
        expert = EXPERT_KEY.search(layer[2])
        if expert:
            owner = int(expert[1]) // per_rank
            storage[index][owner] += size
        else:
            replicated[index] += size
            if index<depth and layer[2] in ADAPTER_TARGETS:
                if len(shape)!=2:
                    raise ValueError("An official targeted LoRA projection is not a matrix")
                adaptation[index] += 8*sum(shape)*16

    @lru_cache(maxsize=None)
    def span(lo,hi):
        selection = range(lo,hi+int(hi==depth))
        dense = sum(replicated[i] for i in selection)
        if lo==0:
            dense += shape_bytes["model.embed_tokens.weight"][1]
        if hi==depth:
            dense += sum(shape_bytes[k][1] for k in EDGE_KEYS-{"model.embed_tokens.weight"})
        ranged = [sum(storage[i][rank] for i in selection) for rank in range(experts)]
        adapter = sum(adaptation[i] for i in selection)
        return dense,max(ranged),adapter

    return span


def projection(config, owners, shapes, world, pipeline):
    depth=config["num_hidden_layers"]
    ep=world//pipeline
    if world%pipeline or 32%ep:
        raise ValueError("GBS32 and microbatch one require a whole DP accumulation")
    cuts=(*owners,depth)
    cost=span_costs(config,shapes,ep)

    @lru_cache(maxsize=None)
    def solve(start,left):
        if left==1:
            weight=sum(cost(cuts[start],depth))
            return weight,weight**2,(depth,)
        options=[]
        for i in range(start+1,len(cuts)-left+1):
            weight=sum(cost(cuts[start],cuts[i]))
            remaining, squares, tail=solve(i,left-1)
            options.append((max(weight,remaining),weight**2+squares,(cuts[i],*tail)))
        return min(options)

    _,_,ends=solve(0,pipeline)
    estimates=[]
    for start,stop in zip((0,*ends[:-1]),ends,strict=True):
        rep,expert,adapter=cost(start,stop)
        estimates.append({"decoder_span":[start,stop],"replicated_weight_bytes":rep,
                          "worst_local_routed_expert_weight_bytes":expert,"adapter_fp32_param_grad_adam_bytes":adapter,
                          "raw_resident_per_rank_bytes":rep+expert+adapter,
                          "unallocated_before_runtime_bytes":CAPACITY-rep-expert-adapter,
                          "includes_original_mtp":stop==depth})
    return {"world":world,"nodes_at_8_dcu":world//8,"tensor_parallel":1,"pipeline_parallel":pipeline,
            "data_parallel_including_experts":ep,"expert_parallel":ep,"expert_data_parallel":1,
            "microbatch":1,"global_batch":32,"gradient_accumulation":32//ep,"stages":estimates,
            "minimum_raw_headroom_bytes":min(x["unallocated_before_runtime_bytes"] for x in estimates)}


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("published_model",type=Path)
    cli.add_argument("--snapshot-sha",required=True)
    cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args()
    root=a.published_model.resolve(strict=True)
    if root.name!=REVISION:
        raise ValueError("Use the actual atomic official BF16 consumer snapshot")
    snap=read_json(root/"snapshot-manifest.json",a.snapshot_sha)
    config=read_json(root/"config.json",snap["official_metadata"]["config.json"])
    mapping=read_json(root/"model.safetensors.index.json",snap["official_metadata"]["model.safetensors.index.json"])["weight_map"]
    owners,_=inspect_source(config,mapping)
    shapes, dtypes=tensors(root,snap["shards"],mapping)
    report={"original_snapshot_sha256":a.snapshot_sha,"n_original_headers":len(snap["shards"]),
            "original_tensors":len(shapes),"raw_weight_bytes_by_dtype":dtypes,"base_model_executed":False,
            "device_allocations":0,"card_capacity_bytes":CAPACITY,
            "design_boundary":"Raw per-rank checkpoint and FP32 LoRA/gradient/Adam allocation estimate only. Activations, collectives, allocator, native copies, import and actual fit are unmeasured.",
            "expert_assignment":"Contiguous groups of original routed expert indices within each stage; stage dense and shared weights replicated across DP/EP coordinates.",
            "layouts":[projection(config,owners,shapes,w,pp) for w,pps in LAYOUTS.items() for pp in pps]}
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(report,f,sort_keys=True,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
