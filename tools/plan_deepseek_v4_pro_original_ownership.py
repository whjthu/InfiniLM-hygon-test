"""Validate original Pro tensor coverage and bound the proposed physical layout."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


MANIFEST = "83dbd40ca0a80ca08e3ef6d27b1e7a7c3c342d6a35d763592b2faf1de174c6b2"
INDEX = "a3a39b9ccb4e729851922fc9c770f5c5755e7b9d7e96cd02c23f0e12b5e25cb9"
REVISION = "b5968e9190ef611bbf34a7229255be88a0e937c1"
SOURCE = re.compile(r"(?P<layer>layers\.[0-9]+|mtp\.0)\.(?P<name>.+)")
EXPERT = re.compile(r"ffn\.experts\.(?P<expert>[0-9]+)\.(?P<part>w[123])\.(?P<member>scale|weight)")
SIDES = {"embed.weight", "hc_head_base","hc_head_fn","hc_head_scale","norm.weight","head.weight"}
EXPERT_KEYS = {(part, member) for part in ("w1","w2","w3") for member in ("scale","weight")}
HIDDEN, EXPERT_WIDTH, EXPERT_COUNT = 7168, 3072, 384
DEVICES = ((32,4,8,4,7,6),(64,8,8,8,7,6),(128,8,16,8,3,2))


def read_pin(path, expected):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError(f"Unexpected publisher source: {path.name}")
    return json.loads(raw)


def collect(manifest, index):
    if manifest["revision"]!=REVISION or manifest["weight_file_bytes"]!=864721029744:
        raise ValueError("Expected the original Pro revision")
    mapping=index["weight_map"]
    if len(mapping)!=145116:
        raise ValueError("Incorrect published tensor denominator")
    shard_bytes={item["filename"]:item["bytes"] for item in manifest["assets"]}
    expected_shards={f"model-{i:05d}-of-00064.safetensors" for i in range(1,65)}
    if shard_bytes.keys()!=expected_shards or set(mapping.values())!=expected_shards:
        raise ValueError("The index and publisher manifest disagree on shard identities")
    owners=defaultdict(list)
    experts=defaultdict(lambda:defaultdict(set))
    indexer_layers=set()
    router_hash=set()
    router_bias=set()
    for key, shard in mapping.items():
        if key in SIDES:
            owner="input" if key=="embed.weight" else "output"
        else:
            entry=SOURCE.fullmatch(key)
            if not entry:
                raise ValueError(f"Unowned original tensor: {key}")
            owner=entry["layer"]
            if owner.startswith("layers."):
                layer=int(owner.split(".")[1])
                if not 0<=layer<61:
                    raise ValueError("Invalid decoder layer")
                if entry["name"].startswith("attn.indexer."):
                    indexer_layers.add(layer)
                if entry["name"]=="ffn.gate.tid2eid":
                    router_hash.add(layer)
                if entry["name"]=="ffn.gate.bias":
                    router_bias.add(layer)
            match=EXPERT.fullmatch(entry["name"])
            if match is not None:
                expert=int(match["expert"])
                if not 0<=expert<EXPERT_COUNT:
                    raise ValueError("Invalid routed expert")
                experts[owner][expert].add((match["part"],match["member"]))
            elif entry["name"].startswith("ffn.experts."):
                raise ValueError("Unknown original routed expert member")
        owners[owner].append((key,shard))
    expected_owners={"input","output","mtp.0",*(f"layers.{i}" for i in range(61))}
    if (set(owners)!=expected_owners or set(experts)!=expected_owners-{"input","output"}
            or any(set(ids)!=set(range(EXPERT_COUNT)) or any(values!=EXPERT_KEYS for values in ids.values())
                   for ids in experts.values())):
        raise ValueError("Missing original layer or expert weight/scale member")
    if set(key for prefix in ("input","output") for key,_ in owners[prefix])!=SIDES:
        raise ValueError("Missing embedding or final projection blocks")
    if any(len({shard for _,shard in keys})!=1 for keys in owners.values()):
        raise ValueError("A published layer spans more than one checkpoint shard")
    actual=Counter({owner:len(keys) for owner,keys in owners.items()})
    if (actual["mtp.0"]!=2343 or actual["input"]!=1 or actual["output"]!=5
            or sum(actual.values())!=145116):
        raise ValueError("The full original MTP or endpoint tensor set changed")
    return shard_bytes, owners, actual, indexer_layers,router_hash,router_bias


def make_layout(world, tp, pp, ep, first, last, owners, shard_bytes):
    middle, extra=divmod(61-first-last,pp-2)
    if tp*pp!=world or ep!=tp or extra or EXPERT_COUNT%ep:
        raise ValueError("Invalid DP1 / ETP1 candidate topology")
    stage_layers=[first]+[middle]*(pp-2)+[last]
    sections=[]
    next_layer=0
    for stage_id,count in enumerate(stage_layers):
        keys=[f"layers.{i}" for i in range(next_layer,next_layer+count)]
        if stage_id==0:
            keys.insert(0,"input")
        if stage_id==pp-1:
            keys.extend(("output","mtp.0"))
        paths=sorted({shard for key in keys for _,shard in owners[key]})
        experts=EXPERT_COUNT//ep
        moe_units=count+(stage_id==pp-1)
        physical_fp4_expert_bytes=experts*moe_units*3*EXPERT_WIDTH*HIDDEN//2
        physical_fp4_scale_bytes=experts*moe_units*3*EXPERT_WIDTH*HIDDEN//32
        bf16_expert_bytes=experts*moe_units*3*EXPERT_WIDTH*HIDDEN*2
        sections.append({"stage":stage_id,"decoder_range":[next_layer,next_layer+count],
                         "original_shards":paths,"bytes_with_full_shard_reads":sum(shard_bytes[p] for p in paths),
                         "original_tensor_keys":sum(len(owners[key]) for key in keys),"local_experts":experts,
                         "owns_mtp":stage_id==pp-1,"owns_embedding":stage_id==0,
                         "potential_read_dependencies":["embed.weight"] if stage_id==pp-1 else [],
                         "bytes_per_rank_routed_experts_and_scales_packed":physical_fp4_expert_bytes+physical_fp4_scale_bytes,
                         "bytes_per_rank_routed_experts_only_bf16":bf16_expert_bytes})
        next_layer+=count
    if (next_layer!=61 or sum(s["original_tensor_keys"] for s in sections)!=145116
            or sum(s["bytes_with_full_shard_reads"] for s in sections)!=864721029744):
        raise ValueError("Pipeline stages omit or duplicate authoritative tensors or files")
    return {"world":world,"nodes_at_eight_per_node":world//8,"tp":tp,"pp":pp,"ep":ep,"expert_tp":1,
            "dense_dp":1,"expert_dp":1,"sections":sections,"placed_training_ranks":False,
            "max_routed_experts_only_bf16_bytes_per_rank":max(s["bytes_per_rank_routed_experts_only_bf16"] for s in sections),
            "max_routed_experts_packed_and_scale_bytes_per_rank":max(s["bytes_per_rank_routed_experts_and_scales_packed"]
                                                                   for s in sections)}


def plan(manifest, index):
    shard_bytes,owners,counts,indexers,hrouters,routers=collect(manifest,index)
    return {"model":"deepseek-ai/DeepSeek-V4-Pro","revision":REVISION,"indexed_tensors":145116,
            "scope":"Official-key ownership and expert storage arithmetic. No payload, model loading or device execution.",
            "index_sha256":INDEX,"manifest_sha256":MANIFEST,"keys_by_original_owner":dict(sorted(counts.items())),
            "indexer_layers":sorted(indexers),"hash_router_layers":sorted(hrouters),"learned_bias_router_layers":sorted(routers),
            "layouts":[make_layout(*design,owners,shard_bytes) for design in DEVICES]}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("index",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    report=plan(read_pin(args.manifest,MANIFEST),read_pin(args.index,INDEX))
    with args.output.open("x",encoding="utf-8",newline="\n") as stream:
        print(json.dumps(report,sort_keys=True,allow_nan=False),file=stream)
    print(json.dumps({"layouts":len(report["layouts"]),"original_tensor_keys":report["indexed_tensors"],
                      "output_sha256":sha256(args.output.read_bytes()).hexdigest()}))


if __name__=="__main__":
    main()
