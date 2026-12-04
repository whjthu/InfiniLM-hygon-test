"""Read verified Pro safetensors headers and derive exact BF16 row partitions."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


REVISION="b5968e9190ef611bbf34a7229255be88a0e937c1"
SHARD01="model-00001-of-00064.safetensors"
SHARD01_BYTES=1853358176
SHARD01_SHA="0ef64d991b80c86f24bd78d1bac9d452d95bc78e6b1d8feb6a182dae0240c7e5"
DTYPE_BYTES={"BF16":2,"F32":4,"I64":8,"I8":1,"F8_E4M3":1,"F8_E8M0":1}


def unique_members(pairs):
    values={}
    for key, value in pairs:
        if key in values:
            raise ValueError("Duplicate serialized safetensors key")
        values[key]=value
    return values


def open_header(stream, size):
    start=stream.read(8)
    if len(start)!=8:
        raise ValueError("Truncated size prefix")
    maximum=int.from_bytes(start,"little")
    if not 0<maximum<=4*1024*1024 or 8+maximum>=size:
        raise ValueError("Unexpected safetensors header size")
    body=stream.read(maximum)
    if len(body)!=maximum:
        raise ValueError("Truncated safetensors header")
    entries=json.loads(body,object_pairs_hook=unique_members)
    metadata=entries.pop("__metadata__",{})
    if not isinstance(metadata,dict) or any(not isinstance(value,str) for value in metadata.values()):
        raise ValueError("Invalid safetensors user metadata")
    spans=[]
    for name, entry in entries.items():
        shape=entry["shape"]
        if (not isinstance(shape,list) or any(type(axis) is not int or axis<=0 for axis in shape)
                or entry["dtype"] not in DTYPE_BYTES):
            raise ValueError("Unexpected physical dtype or shape")
        extent=DTYPE_BYTES[entry["dtype"]]
        for axis in shape:
            extent*=axis
        lo,hi=entry["data_offsets"]
        if type(lo) is not int or type(hi) is not int or not 0<=lo<hi<=size-8-maximum or hi-lo!=extent:
            raise ValueError(f"Invalid physical extent: {name}")
        spans.append((lo,hi))
    edge=0
    for lo,hi in sorted(spans):
        if lo!=edge:
            raise ValueError("Gap or overlap in the original shard data")
        edge=hi
    if edge!=size-8-maximum:
        raise ValueError("Trailing data or missing indexed tensors")
    return 8+maximum,entries,sha256(start+body).hexdigest()


def read_receipt(shard, verified):
    evidence=json.loads(verified.read_bytes())
    if (evidence["state"]!="complete" or evidence["id"]!="deepseek-v4-pro-00001"
            or evidence["verified"]!="publisher_sha256" or evidence["sha256"]!=SHARD01_SHA
            or evidence["bytes"]!=SHARD01_BYTES or shard.stat().st_size!=SHARD01_BYTES
            or shard.name!=SHARD01 or verified.parent!=shard.parent):
        raise ValueError("Expected the original sealed complete DeepSeek-V4-Pro shard 01")
    return evidence


def rank_bounds(total_rows, world, rank):
    if world not in (4,8) or not 0<=rank<world or total_rows%world:
        raise ValueError("The embedding vocabulary must evenly match the proposed TP assignment")
    per_rank=total_rows//world
    return rank*per_rank,(rank+1)*per_rank


def read_vocab_rows(stream, base, embed, ids):
    n_vocab,width=embed["shape"]
    if embed["dtype"]!="BF16" or (n_vocab,width)!=(129280,7168):
        raise ValueError("Unexpected original embedding geometry")
    low,_=embed["data_offsets"]
    result={}
    for ident in ids:
        if type(ident) is not int or not 0<=ident<n_vocab or ident in result:
            raise ValueError("Invalid or duplicate original token ID")
        stream.seek(base+low+ident*width*2)
        raw=stream.read(width*2)
        if len(raw)!=width*2:
            raise ValueError("Truncated original vocabulary row")
        result[ident]=raw
    return result


def sha_file(stream):
    value=sha256()
    for block in iter(lambda:stream.read(8*1024*1024),b""):
        value.update(block)
    return value.hexdigest()


def verify_embedding(shard, receipt, test_ids):
    import torch

    if torch.cuda.device_count()!=0:
        raise ValueError("This original embedding verification uses zero DCUs")
    read_receipt(shard,receipt)
    with shard.open("rb") as stream:
        identity=sha_file(stream)
        if identity!=SHARD01_SHA:
            raise ValueError("Independent whole-file SHA-256 differs")
        stream.seek(0)
        base,entries,header_sha=open_header(stream,SHARD01_BYTES)
        if set(entries)!={"embed.weight"}:
            raise ValueError("Shard 01 must contain exactly one original tensor")
        embed=entries["embed.weight"]
        if not test_ids:
            test_ids=[0,1,16159,16160,32319,32320,64639,64640,96959,96960,129279]
        expected=read_vocab_rows(stream,base,embed,test_ids)
        width=embed["shape"][1]
        output={}
        for world in (4,8):
            reduced=torch.zeros((len(test_ids),width),dtype=torch.bfloat16)
            hits=Counter()
            aliases=[]
            for rank in range(world):
                start,end=rank_bounds(embed["shape"][0],world,rank)
                requested=[token for token in test_ids if start<=token<end]
                values=read_vocab_rows(stream,base,embed,requested)
                for index, token in enumerate(test_ids):
                    if token in values:
                        flattened=torch.frombuffer(bytearray(values[token]),dtype=torch.bfloat16)
                        if not torch.isfinite(flattened).all():
                            raise ValueError("Nonfinite original embedding")
                        reduced[index]+=flattened
                        hits[token]+=1
                aliases.append({"rank":rank,"ids":[start,end],"num_probed_rows":len(requested)})
            target=torch.stack([torch.frombuffer(bytearray(expected[token]),dtype=torch.bfloat16) for token in test_ids])
            if any(hits[token]!=1 for token in test_ids) or not torch.equal(reduced,target):
                raise ValueError("Vocabulary-parallel requests did not reconstruct the original tensor rows")
            output[str(world)]={"ranks":aliases,"output_sha256":sha256(reduced.view(torch.uint8).numpy().tobytes()).hexdigest()}
    return {"revision":REVISION,"shard_sha256":identity,"shard_bytes":SHARD01_BYTES,"header_sha256":header_sha,
            "tensor":"embed.weight","dtype":"BF16","shape":embed["shape"],"verified_rows":len(test_ids),
            "logical_bytes_per_probed_row":width*2,"vocabulary_partition":output,"accelerators":0,
            "decoder_layers_executed":0,"full_model_loads":0,"optimizer_updates":0}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("shard",type=Path)
    parser.add_argument("download_receipt",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--test-id",action="append",type=int,default=[])
    args=parser.parse_args()
    result=verify_embedding(args.shard,args.download_receipt,args.test_id)
    with args.output.open("x",encoding="utf-8",newline="\n") as stream:
        print(json.dumps(result,sort_keys=True,allow_nan=False),file=stream)
    print(json.dumps({"receipt_sha256":sha256(args.output.read_bytes()).hexdigest(),"verified_rows":result["verified_rows"]}))


if __name__=="__main__":
    main()
