"""Run one real GLM-5.3 SFT update per process, with CP1/CP2 recovery."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
from torch import distributed as dist
from torch.utils.checkpoint import checkpoint

from glm53_native_expert_parallel import local_expert_parallel
from glm53_original_hf_pipeline_stage import Stage
from materialize_glm53_pp2_ep32_rank_weights import (
    REVISION, SNAPSHOT_SHA, check_free, initialize, materialize, read, store,
)


VIEW_SHA = "851d11f7edd6a4bca3c4206d9e4c936b3a5dff95c9dbafc76812ab8358b37d7b"
RANK_MAP_SHA = "5a762168a7a61bd86da8c6d66b36595ab30874d6e201491fed644d23b6bb19c7"
LIMIT, GLOBAL_BATCH, EP = 384, 32, 32


def check_device_routes(group, device, rank, output):
    """Prove native 32-rank BF16 forward and gradient before bulk checkpoint I/O."""
    index=dist.get_rank(group)
    hidden=torch.linspace(-.25,.25,3*6144,device=device,dtype=torch.bfloat16).reshape(3,6144)
    hidden=(hidden+index/256).detach().requires_grad_()
    weights=torch.linspace(0.,1.,24,device=device).reshape(3,8).softmax(-1).requires_grad_()
    expert=torch.arange(24,device=device).reshape(3,8)
    expert=(expert*23+index*11)%256
    contraction=torch.linspace(.25,.75,256,device=device,dtype=torch.bfloat16)

    def local(x, e):
        return x*contraction[index*8:(index+1)*8][e,None]

    observed=local_expert_parallel(hidden,expert,weights,256,group,local)
    gd,gw=torch.autograd.grad(observed.float().square().mean(),(hidden,weights))
    reference_hidden=hidden.detach().float().cpu().requires_grad_()
    reference_weights=weights.detach().float().cpu().requires_grad_()
    coeff=contraction.float().cpu()[expert.cpu()]
    reference_slot=(reference_hidden[:,None,:]*coeff[:,:,None]).bfloat16().float()
    oracle=(reference_slot*reference_weights[:,:,None]).sum(1).bfloat16().float()
    rd,rw=torch.autograd.grad(oracle.square().mean(),(reference_hidden,reference_weights))
    errors={}
    for name,native,reference,tolerance in (("output",observed,oracle,.004),("hidden_grad",gd,rd,.015),("route_grad",gw,rw,.015)):
        rel=(native.detach().float().cpu()-reference).norm()/reference.norm()
        if not torch.isfinite(rel) or float(rel)>tolerance or not torch.isfinite(native).all():
            raise ValueError(f"Physical BF16 expert collective failed numerical screening: {name}")
        errors[name]=float(rel)
    store(output/f"rank{rank:02d}-ep-witness.json",{"rank":rank,"expert_parallel_ranks":32,
          "width":6144,"top_k":8,"dtype":"bfloat16","relative_l2":errors})


def read_batch(path, update, dp, device, pad):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=VIEW_SHA:
        raise ValueError("The original frozen first two SFT inputs changed")
    rows=[json.loads(line) for line in raw.splitlines()]
    offset=(update-1)*GLOBAL_BATCH+dp
    row=rows[offset]
    length=len(row["input_ids"])
    if (len(rows)!=64 or row["ordinal"]!=offset or row["update"]!=update or not 0<length<=LIMIT
            or length!=len(row["labels"]) or not any(x!=-100 for x in row["labels"])):
        raise ValueError("Wrong rank, official token budget or supervised assistant labels")
    tokens=torch.tensor([row["input_ids"]+[pad]*(LIMIT-length)],device=device)
    labels=torch.tensor([row["labels"]+[-100]*(LIMIT-length)],device=device)
    positions=torch.arange(LIMIT,device=device).reshape(1,-1)
    causal=positions.reshape(1,1,1,LIMIT)<=positions.reshape(1,1,LIMIT,1)
    ignore=positions.reshape(1,1,1,LIMIT)>=length
    mask=torch.zeros((1,1,LIMIT,LIMIT),device=device,dtype=torch.float32)
    mask.masked_fill_(~causal | ignore,float("-inf"))
    shifted=positions.roll(-1,-1)
    shifted[:,-1]=0
    m_mask=mask.clone()
    m_mask[...,length-1:]=float("-inf")
    return tokens,labels,positions,mask,shifted,m_mask


def load_rank(args,rank,device):
    model=args.model.resolve(strict=True)
    if model.name!=REVISION:
        raise ValueError("Expected the published original BF16 model")
    snap=read(model/"snapshot-manifest.json",SNAPSHOT_SHA)
    cfg=read(model/"config.json",snap["official_metadata"]["config.json"])
    metadata=read(args.plan/"manifest.json",RANK_MAP_SHA)
    spec=metadata["ranks"][rank]
    if spec["rank"]!=rank or spec["pipeline"]!=rank//EP:
        raise ValueError("Actual worker mapped to the wrong original model partition")
    rows=[]
    for field in ("replicated","routed"):
        p=spec[field]
        rows.extend(read(args.plan/p["path"],p["sha256"]))
    weights,hardware=materialize(torch,model,snap,rows,device,rank,args.output)
    report={"rank":rank,"reference_bytes":spec["raw_bytes"],"original_mtp_members":spec["mtp_tensors"],**hardware}
    if report["resident_bytes"]!=report["reference_bytes"]:
        raise ValueError("Actual rank did not load all original weights")
    store(args.output/f"rank{rank:02d}-actual-loaded.json",report)
    return cfg,weights


def checkpoint_restore(args,stage,opt,schedule,rank,device):
    if args.update==1:
        if args.resume is not None:
            raise ValueError("The initial original GLM update starts with a fresh optimizer")
        return
    if args.resume is None or not args.resume.is_dir():
        raise ValueError("Start update two from the separately verified original CP1")
    done=read(args.resume/"checkpoint-manifest.json",args.resume_sha)
    previous=done["rank_states"][rank]
    saved=args.resume/previous["name"]
    raw=saved.read_bytes()
    if (sha256(raw).hexdigest()!=previous["sha256"] or done["update"]!=1 or done["data_sha256"]!=VIEW_SHA
            or done["snapshot_sha256"]!=SNAPSHOT_SHA or done["device_ranks"]!=64):
        raise ValueError("Original CP1 does not identify this exact next rank/sample cursor")
    from io import BytesIO
    state=torch.load(BytesIO(raw),map_location="cpu",weights_only=True)
    local={n:v for n,v in stage.named_parameters() if v.requires_grad}
    if set(local)!=set(state["adapters"]) or (state["rank"],state["step"],state["data_cursor"])!=(rank,1,32):
        raise ValueError("Rank, adapter ownership or exact sample cursor differs from original CP1")
    with torch.no_grad():
        for name,parameter in local.items():
            parameter.copy_(state["adapters"][name])
    opt.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["scheduler"])
    if (schedule.last_epoch!=1 or {float(v["step"]) for v in opt.state.values()}!={1}
            or any(not torch.equal(p.detach().cpu(),state["adapters"][k]) for k,p in local.items())):
        raise ValueError("The fresh process did not reconstruct the exact prior optimizer and LoRA state")
    torch.set_rng_state(state["rng_cpu"])
    torch.cuda.set_rng_state(state["rng_dcu"],device)


def reasoned_loss(logits, targets, stage_group):
    if logits.shape[:2]!=targets.shape or not torch.isfinite(logits).all():
        raise ValueError("Original causal logits are nonfinite or misaligned with the frozen assistant mask")
    total=(targets!=-100).sum()
    dist.all_reduce(total,group=stage_group)
    unscaled=nn_cross_entropy(logits.float().flatten(0,1),targets.flatten())
    if total.item()==0:
        raise ValueError("Missing valid supervised token denominator across the stage group")
    return unscaled/total,{"rank_loss_sum":unscaled.detach().item(),"actual_global_tokens":total.item()}


def nn_cross_entropy(logits,labels):
    return torch.nn.functional.cross_entropy(logits,labels,reduction="sum",ignore_index=-100)


def execute_pipeline(stage, batch, rank, device, group):
    tokens,labels,pos,mask,mtppos,mtpmask=batch
    coordinate=rank%32
    if rank<32:
        check_free(torch,device)
        frozen_embedding=stage.input_embeddings(tokens)
        intermediate=checkpoint(stage.blocks,frozen_embedding,mask,pos,use_reentrant=False)
        check_free(torch,device)
        shifted=frozen_embedding.roll(-1,dims=1).contiguous()
        shifted[:,-1].zero_()
        dist.send(intermediate.detach().contiguous(),dst=coordinate+32)
        dist.send(shifted,dst=coordinate+32)
        upstream=torch.empty_like(intermediate)
        dist.recv(upstream,src=coordinate+32)
        intermediate.backward(upstream)
        return {"after_pipeline_gradient_free_bytes":check_free(torch,device)[0]}
    tensor=torch.empty((1,LIMIT,6144),device=device,dtype=torch.bfloat16)
    mtp_in=torch.empty_like(tensor)
    dist.recv(tensor,src=coordinate)
    dist.recv(mtp_in,src=coordinate)
    tensor.requires_grad_()
    h=checkpoint(stage.blocks,tensor,mask,pos,use_reentrant=False)
    check_free(torch,device)
    main,measured_main=reasoned_loss(stage.main_logits(h)[:,:-1],labels[:,1:],group)
    mtp,measured_mtp=reasoned_loss(stage.mtp_logits(h,mtp_in,mtpmask,mtppos)[:,:-2],labels[:,2:],group)
    loss=main+0.1*mtp
    if not torch.isfinite(loss):
        raise ValueError("The full original main plus MTP loss is not finite")
    check_free(torch,device)
    loss.backward()
    free,_=check_free(torch,device)
    dist.send(tensor.grad.contiguous(),dst=coordinate)
    return {"main":measured_main,"mtp":measured_mtp,"backward_finite_loss":loss.detach().item(),
            "after_pipeline_gradient_free_bytes":free}


def update_and_checkpoint(args, stage, opt, schedule, rank, device, group, measures):
    adapters={n:v for n,v in stage.named_parameters() if v.requires_grad}
    nonzero=0
    squares=torch.zeros((),device=device)
    for p in adapters.values():
        if p.grad is None or not torch.isfinite(p.grad).all():
            raise ValueError("Missing finite gradients in a targeted FFN-independent attention adapter")
        dist.all_reduce(p.grad,group=group)
        nonzero+=bool(p.grad.count_nonzero())
        squares+=p.grad.float().square().sum()
    dist.all_reduce(squares)
    norm=(squares/32).sqrt()
    if not torch.isfinite(norm) or norm<=0 or not nonzero:
        raise ValueError("All replicated attention LoRA gradients are missing or invalid")
    factor=(1/norm).clamp(max=1)
    prior={n:v.detach().clone() for n,v in adapters.items()}
    for p in adapters.values():
        p.grad.mul_(factor)
    opt.step()
    schedule.step()
    changed=sum(not torch.equal(prior[n],v) for n,v in adapters.items())
    if not changed or any(p.grad is not None for p in stage.parameters() if not p.requires_grad):
        raise ValueError("The original checkpoint escaped its full frozen scope or LoRA did not change")
    f=args.output/f"rank{rank:02d}-step{args.update}.pt"
    with f.open("xb") as stream:
        torch.save({"rank":rank,"step":args.update,"data_cursor":args.update*32,
            "adapters":{n:v.detach() for n,v in adapters.items()},"optimizer":opt.state_dict(),
            "scheduler":schedule.state_dict(),"rng_cpu":torch.get_rng_state(),"rng_dcu":torch.cuda.get_rng_state(device)},stream)
    observed={"rank":rank,"name":f.name,"sha256":sha256(f.read_bytes()).hexdigest(),
        "changed_adapter_tensors":changed,"free_after_bytes":check_free(torch,device)[0],
        "global_preclip_grad_norm":float(norm),"independent_rank_loss":measures}
    found=[None]*64
    dist.all_gather_object(found,observed)
    if rank==0:
        missing=set(range(64))-{x["rank"] for x in found}
        if missing:
            raise ValueError("The all-rank original checkpoint is incomplete")
        store(args.output/"checkpoint-manifest.json",{"update":args.update,"device_ranks":64,"data_sha256":VIEW_SHA,
           "snapshot_sha256":SNAPSHOT_SHA,"rank_states":found,"resume_sha256":args.resume_sha,
           "elapsed_model_updates":1,"original_mtp_branch_executed":True})


def main():
    cli=ArgumentParser(description=__doc__)
    for name in ("model","plan","inputs","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--hosts",nargs=8,required=True)
    cli.add_argument("--update",type=int,choices=(1,2),required=True)
    cli.add_argument("--resume",type=Path)
    cli.add_argument("--resume-sha")
    a=cli.parse_args()
    rank, local, device=initialize(torch,a.hosts)
    try:
        a.output=a.output.resolve(strict=True)
        # Every process creates both groups in the same order; compute and
        # optimizer reductions are local to the corresponding pipeline stage.
        stage_groups=[dist.new_group(list(range(i*32,(i+1)*32))) for i in range(2)]
        group=stage_groups[rank//32]
        check_device_routes(group,device,rank,a.output)
        cfg,weights=load_rank(a,rank,device)
        stage=Stage(cfg,weights,rank,group).train()
        optimizer=torch.optim.AdamW((p for p in stage.parameters() if p.requires_grad),lr=5e-5,weight_decay=.01)
        schedule=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.0)
        checkpoint_restore(a,stage,optimizer,schedule,rank,device)
        pad=cfg.get("pad_token_id")
        if not isinstance(pad,int):
            raise ValueError("Resolve the official padding token before any forward")
        batch=read_batch(a.inputs,a.update,rank%32,device,pad)
        scores=execute_pipeline(stage,batch,rank,device,group)
        update_and_checkpoint(a,stage,optimizer,schedule,rank,device,group,scores)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
