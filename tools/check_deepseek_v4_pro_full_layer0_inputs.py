"""Independently verify the full original Layer-0 shard and actual hash routes."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from struct import unpack

from deepseek_v4_pro_official_shard_loader import open_header, sha_file


SHARD_BYTES=13874726024
SHARD_SHA="a2eba858e27f76c45c72be841904fdab61430038d10a6eb1315382c463edd05b"
HEADER_SHA="b90fedfcdc1b220e05eaa4e48427d99638c9da8f31195217056af72917205ca9"
TOKEN_IDS_SHA="01b9ccb1f5d288bb1c596b93fe346eedf4ec3df4a31623f61f12886576f58426"
EXPERT_ROWS=384
ROUTES=6


def run(shard, receipt, token_ids):
    tracked=json.loads(receipt.read_bytes())
    if (tracked["state"]!="complete" or tracked["verified"]!="publisher_sha256"
            or (tracked["sha256"],tracked["bytes"],shard.stat().st_size)!=(SHARD_SHA,SHARD_BYTES,SHARD_BYTES)):
        raise ValueError("The pinned original implementation requires the complete, sealed archive")
    tokens_raw=token_ids.read_bytes()
    tokens=json.loads(tokens_raw)
    if len(tokens)!=256 or sha256(tokens_raw).hexdigest()!=TOKEN_IDS_SHA:
        raise ValueError("The original tokenizer qualification contains a different token sequence")
    with shard.open("rb") as stream:
        if sha_file(stream)!=SHARD_SHA:
            raise ValueError("Independent original Pro payload hash differs")
        stream.seek(0)
        base,entries,header_sha=open_header(stream,SHARD_BYTES)
        if header_sha!=HEADER_SHA or len(entries)!=2337:
            raise ValueError("Wrong original Layer-0 heading")
        match=entries["layers.0.ffn.gate.tid2eid"]
        if match["dtype"]!="I64" or match["shape"]!=[129280,6]:
            raise ValueError("The original executable router table is required")
        routing={}
        for token in sorted(set(tokens)):
            if type(token) is not int or not 0<=token<129280:
                raise ValueError("Invalid original token identifier")
            stream.seek(base+match["data_offsets"][0]+token*ROUTES*8)
            values=unpack("<6q",stream.read(ROUTES*8))
            if len(set(values))!=ROUTES or min(values)<0 or max(values)>=EXPERT_ROWS:
                raise ValueError("The original hash table selected invalid experts")
            routing[token]=values
    actual_experts={expert for selected in routing.values() for expert in selected}
    selected_bytes=0
    bf16_expert_bytes=0
    for expert in actual_experts:
        for piece in ("w1","w2","w3"):
            weights=entries[f"layers.0.ffn.experts.{expert}.{piece}.weight"]
            scale=entries[f"layers.0.ffn.experts.{expert}.{piece}.scale"]
            physical=weights["data_offsets"][1]-weights["data_offsets"][0]
            if weights["dtype"]!="I8" or scale["dtype"]!="F8_E8M0" or physical!=7168*3072//2:
                raise ValueError("Original packed FP4 geometry differs")
            selected_bytes+=physical+(scale["data_offsets"][1]-scale["data_offsets"][0])
            bf16_expert_bytes+=physical*4
    return {"shard_sha256":SHARD_SHA,"shard_bytes":SHARD_BYTES,"header_sha256":header_sha,"layer0_keys":len(entries),
            "tokens":len(tokens),"distinct_tokens":len(routing),"token_ids_sha256":TOKEN_IDS_SHA,
            "router_rows_sha256":sha256(json.dumps(routing,sort_keys=True).encode()).hexdigest(),
            "routed_assignments":len(tokens)*ROUTES,"selected_experts":len(actual_experts),"eligible_experts":EXPERT_ROWS,
            "selected_expert_packed_bytes":selected_bytes,"selected_expert_bf16_tensor_bytes":bf16_expert_bytes,
            "forward_executed":False,"optimizer_updates":0}


def main():
    parser=ArgumentParser(description=__doc__)
    for name in ("shard","receipt","token_ids","output"):
        parser.add_argument(name,type=Path,metavar=name.replace("_","-"))
    args=parser.parse_args()
    result=run(args.shard,args.receipt,args.token_ids)
    with args.output.open("x",encoding="utf-8",newline="\n") as f:
        print(json.dumps(result,sort_keys=True,allow_nan=False),file=f)
    print(json.dumps(dict(result,result_sha256=sha256(args.output.read_bytes()).hexdigest()),sort_keys=True))


if __name__=="__main__":
    main()
