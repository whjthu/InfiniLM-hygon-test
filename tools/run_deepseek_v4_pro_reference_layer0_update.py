"""Exercise real original-shard Layer-0 forward, backward and one adapter update."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import time

import torch

from deepseek_v4_pro_official_shard_loader import (SHARD01_BYTES, open_header, read_receipt, read_vocab_rows)
from deepseek_v4_pro_reference_layer0 import Layer0Reference, OriginalLayerWeights, SHARD02_SHA, TOPK, WIDTH


TOKEN_WINDOW = 256


def verify_scope(path, pin):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=pin:
        raise ValueError("Layer-0 qualification scope changed")
    scope=json.loads(raw)
    data=scope["input"]
    if (scope["model"]!="deepseek-ai/DeepSeek-V4-Pro" or scope["revision"]!="b5968e9190ef611bbf34a7229255be88a0e937c1"
            or data["tokens"]!=TOKEN_WINDOW or scope["updates"]!=1 or scope["cards"]!=1
            or data["original_decoder_shard_sha256"]!=SHARD02_SHA):
        raise ValueError("Expected the exact one-card original-weight component scope")
    return scope


def digest(tensor):
    data=tensor.detach().to("cpu").contiguous()
    return sha256(data.view(torch.uint8).numpy().tobytes()).hexdigest()


def prepare_input(scope, tokens_path, shard, receipt):
    raw=tokens_path.read_bytes()
    if sha256(raw).hexdigest()!=scope["input"]["token_ids_sha256"]:
        raise ValueError("Layer-0 causal token input differs")
    tokens=json.loads(raw)
    if len(tokens)!=TOKEN_WINDOW or len(set(tokens))<4:
        raise ValueError("Original tokenizer must supply enough real tokens to the component")
    read_receipt(shard,receipt)
    with shard.open("rb") as stream:
        base,heads,_=open_header(stream,SHARD01_BYTES)
        if set(heads)!={"embed.weight"}:
            raise ValueError("Expected the original BF16 embedding shard")
        rows=read_vocab_rows(stream,base,heads["embed.weight"],sorted(set(tokens)))
    embeds=torch.stack([torch.frombuffer(bytearray(rows[token]),dtype=torch.bfloat16) for token in tokens])
    if embeds.shape!=(TOKEN_WINDOW,WIDTH) or not torch.isfinite(embeds).all():
        raise ValueError("Original tokenizer/embedding input geometry or numerics differs")
    return torch.tensor(tokens,dtype=torch.long),embeds


def exercise(args):
    scope=verify_scope(args.scope,args.scope_sha256)
    parent=os.environ.get("SLURM_JOB_ID","")
    step=os.environ.get("SLURM_STEP_ID","")
    if (not parent.isdecimal() or not step.isdecimal() or torch.cuda.device_count()!=1
            or torch.version.hip!=scope["hip"] or parent!=scope["parent"]
            or socket.gethostname().split(".")[0]!=scope["node"]):
        raise ValueError("Expected exactly one physical Hygon DCU in an original Slurm step")
    device=torch.device("cuda:0")
    free_before,total_device=torch.cuda.mem_get_info(device)
    if free_before<scope["input"]["selected_expert_bf16_tensor_bytes"]+(12<<30):
        raise ValueError("Live device free memory cannot admit the complete original route and reserved buffers")
    tokens,original=prepare_input(scope,args.token_ids,args.embedding_shard,args.embedding_receipt)
    started=time.monotonic()
    initial=original.to(device)
    token_ids=tokens.to(device)
    asserted=initial.detach().requires_grad_(True)
    torch.cuda.reset_peak_memory_stats(device)
    rr=torch.Generator().manual_seed(scope["seed"])
    weights=OriginalLayerWeights(args.decoder_shard,args.decoder_receipt,device)
    model=Layer0Reference(weights,rr)
    before=digest(model.up)
    optimizer=torch.optim.AdamW(model.parameters(),lr=scope["learning_rate"],weight_decay=0)
    output=model(asserted,token_ids)
    torch.cuda.synchronize(device)
    entered=time.monotonic()
    if output.shape!=(TOKEN_WINDOW,4,WIDTH) or not torch.isfinite(output).all():
        raise ValueError("The actual full-width Layer-0 forward failed")
    # A deterministic probe gradient on the HCA output. This component has no vocabulary head or task loss.
    loss=output[128:256,0].float().square().mean()
    loss.backward()
    if (asserted.grad is None or model.up.grad is None or model.down.grad is None
            or not torch.isfinite(asserted.grad).all() or not torch.isfinite(model.up.grad).all()
            or model.up.grad.count_nonzero()==0 or model.down.grad.count_nonzero()!=0
            or any(x.requires_grad or x.grad is not None for x in weights.weights.values())):
        raise ValueError("The tested adapter and frozen-input gradient boundaries differ")
    optimizer.step()
    torch.cuda.synchronize(device)
    ended=time.monotonic()
    if before==digest(model.up) or len(optimizer.state)!=2 or sum(model.last_routes.values())!=TOKEN_WINDOW*TOPK:
        raise ValueError("The original routed component failed its first actual update")
    torch.save({"down":model.down.detach().cpu(),"up":model.up.detach().cpu(),
                "optimizer":optimizer.state_dict(),"scope_sha256":args.scope_sha256},args.output/"reference-adapter.pt")
    result={"parent":parent,"step":f"{parent}.{step}","scope_sha256":args.scope_sha256,
            "input_tokens":TOKEN_WINDOW,"input_sha256":digest(original),"output_sha256":digest(output),
            "component_optimizer_updates":1,"hidden_gradient_norm":float(asserted.grad.float().norm()),
            "adapter_gradient_norm":float(model.up.grad.norm()),"loss":float(loss.detach()),
            "checkpoint_sha256":sha256((args.output/"reference-adapter.pt").read_bytes()).hexdigest(),
            "known_shard_weight_tensor_keys":2337,"logical_original_extents_used":len(weights.used),
            "routed_eligible_experts":384,"selected_experts":len(model.last_routes),
            "routed_assignments":sum(model.last_routes.values()),"actual_original_input_pins_sha256":
            sha256(json.dumps(weights.used,sort_keys=True).encode()).hexdigest(),
            "initial_forward_including_weight_materialization_s":entered-started,"backward_and_update_s":ended-entered,
            "peak_device_allocated_bytes":torch.cuda.max_memory_allocated(device),
            "free_device_bytes_before":free_before,"device_total_bytes":total_device,
            "provider":"PyTorch BF16 expansion reference with float32 reductions and no activation FP8 simulation",
            "full_model_optimizer_updates":0,"native_primus_model":False}
    with (args.output/"result.json").open("x",encoding="utf-8") as stream:
        print(json.dumps(result,sort_keys=True,allow_nan=False),file=stream)
    print(json.dumps(result,sort_keys=True,allow_nan=False))


def main():
    parser=ArgumentParser(description=__doc__)
    for arg in ("scope","token_ids","embedding_shard","embedding_receipt","decoder_shard","decoder_receipt","output"):
        parser.add_argument(arg,type=Path,metavar=arg.replace("_","-"))
    parser.add_argument("--scope-sha256",required=True)
    args=parser.parse_args()
    exercise(args)


if __name__=="__main__":
    main()
