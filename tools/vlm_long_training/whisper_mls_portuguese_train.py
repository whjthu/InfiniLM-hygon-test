"""Run matched eight-rank Portuguese Whisper LoRA updates with resumable state."""

from argparse import ArgumentParser
from contextlib import nullcontext
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random, seed
from time import monotonic

from audio_release_preflight import checksum, pinned, rows, under
from whisper_audio_ddp8 import device_identity, gather, load_model, save, step_identity, verify_model_files
from whisper_audio_update import parameters_sha, write
from whisper_mls_portuguese import RELEASE, configure_prefix, encode


WORLD = 8
ACCUMULATION = 2
BATCH = WORLD * ACCUMULATION
UPDATES = 2400
SEED = 20261204
ARMS = ("token-mean", "utterance-mean")
TERMINALS = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED"}


def schedule(project, release_root):
    receipt = json.loads(pinned(release_root/"receipt.json",RELEASE).read_bytes())
    name = "train.jsonl"
    descriptor = receipt["manifests"][name]
    if (under(project,descriptor["path"])!=release_root/name or
            receipt["private_test"]["included_in_release"] is not False):
        raise ValueError("Expected only the training subset of the frozen release")
    cohort=list(rows(pinned(release_root/name,descriptor["sha256"])))
    if (len(cohort),len({r["id"] for r in cohort}),len({r["pcm_md5"] for r in cohort}),
            len({r["speaker"] for r in cohort}))!=(37533,37533,37533,42):
        raise ValueError("Frozen training denominators differ")
    rng=Random(SEED)
    rng.shuffle(cohort)
    remainder=cohort.copy()
    rng.shuffle(remainder)
    return (cohort+remainder)[:UPDATES*BATCH]


def ordered_waveform(index, item):
    return {"index":index,"id":item["id"],"pcm_md5":item["pcm_md5"],
            "flac_sha256":item["sha256"],"frames":item["frames"]}


def verify_order(project, plan, planned):
    binding=pinned(under(project,plan["ordered_waveforms"]),plan["ordered_waveforms_sha256"])
    for index,(item,frozen) in enumerate(zip(planned,rows(binding),strict=True)):
        if ordered_waveform(index,item)!=frozen:
            raise ValueError("The computed training order differs from the frozen formal waveform dose")


def loss_multiplier(arm, tokens, global_tokens):
    if arm=="token-mean":
        return WORLD/global_tokens
    if arm=="utterance-mean":
        return WORLD/(BATCH*tokens)
    raise ValueError("Unknown loss normalization")


def cpu_lock(path, pin):
    raw=pinned(path,pin).read_bytes()
    record,=[json.loads(line) for line in raw.splitlines() if line.startswith(b'{"counts":')]
    if record["release"]!=RELEASE or len(record["train_samples"])!=2*BATCH:
        raise ValueError("The real CPU canary lock has another dose")
    return record["prefix"],record["train_samples"]


def train_step(torch, dist, project, processor, prefix, wrapped, ddp, optimizer, scheduler,
               parameters, planned, arm, index, rank, lock):
    started=monotonic()
    decoder_start=wrapped.get_base_model().config.decoder_start_token_id
    if decoder_start!=prefix[0]:
        raise ValueError("Actual Whisper decoder start differs")
    encoded=[]
    for micro in range(ACCUMULATION):
        offset=index*BATCH+micro*WORLD+rank
        item=planned[offset]
        features,ids,observed=encode(project,processor,prefix,item)
        if offset<len(lock) and observed!=lock[offset]:
            raise ValueError("Device-runner preprocessing differs from the frozen CPU preflight")
        encoded.append((features,ids,dict(offset=offset,**observed)))
    gathered=gather(dist,[row[2] for row in encoded])
    occurrences=[record for micro in zip(*gathered,strict=True) for record in micro]
    if [row["offset"] for row in occurrences]!=list(range(index*BATCH,(index+1)*BATCH)):
        raise ValueError("Expected all scheduled occurrences exactly once")
    totals={key:sum(row[key] for row in occurrences) for key in ("frames","lexical_tokens","supervised_tokens")}
    optimizer.zero_grad(set_to_none=True)
    summed=torch.zeros(2,device="cuda",dtype=torch.float32)
    for micro,(features,ids,record) in enumerate(encoded):
        target=torch.tensor(ids[1:],device="cuda").unsqueeze(0)
        decoder=torch.tensor(ids[:-1],device="cuda").unsqueeze(0)
        features=torch.from_numpy(features).to(device="cuda",dtype=torch.bfloat16)
        with ddp.no_sync() if micro==0 else nullcontext():
            logits=ddp(input_features=features,decoder_input_ids=decoder,use_cache=False).logits.float()
            ce=torch.nn.functional.cross_entropy(logits.flatten(0,1),target.flatten(),reduction="sum")
            if not torch.isfinite(ce):
                raise ValueError("A native cross-entropy sum is nonfinite")
            (ce*loss_multiplier(arm,record["supervised_tokens"],totals["supervised_tokens"])).backward()
        summed[0]+=ce.detach()
        summed[1]+=ce.detach()/record["supervised_tokens"]
    if any(param.grad is None for param in parameters):
        raise ValueError("A synchronized adapter gradient is missing")
    norm=float(torch.nn.utils.clip_grad_norm_(parameters,1.0,error_if_nonfinite=True))
    if norm<=0:
        raise ValueError("Native optimizer update cannot have a zero gradient")
    learning_rate=optimizer.param_groups[0]["lr"]
    optimizer.step()
    scheduler.step()
    dist.all_reduce(summed)
    elapsed=torch.tensor(monotonic()-started,device="cuda",dtype=torch.float32)
    dist.all_reduce(elapsed,op=dist.ReduceOp.MAX)
    return {"update":index+1,"lr":learning_rate,"gradient_norm":norm,"dose":totals,
            "token_loss":float(summed[0])/totals["supervised_tokens"],"utterance_loss":float(summed[1])/BATCH,
            "max_rank_seconds":elapsed.item(),"occurrences":occurrences}


def restore(torch, checkpoint, pin, end, spec_sha, lock_sha, topology, adapter, frozen, optimizer, scheduler, rank):
    progress=json.loads(pinned(checkpoint/"receipt.json",pin).read_bytes())
    if (progress["step"]!=end or progress["next_occurrence"]!=end*BATCH or progress["accumulation_position"]!=0
            or progress["plan_sha256"]!=spec_sha or progress["lock_sha256"]!=lock_sha
            or progress["topology"]!=topology):
        raise ValueError("Prior checkpoint does not bind the current plan, zero accumulation and rank PCI IDs")
    for name,pin in progress["adapter_files"].items():
        pinned(checkpoint/"adapter"/name,pin)
    own=progress["ranks"][rank]
    if own["rank"]!=rank or own["adapter_sha256"]!=parameters_sha(adapter) or own["frozen_sha256"]!=parameters_sha(frozen):
        raise ValueError("Restored adapter/frozen parameters differ")
    state=torch.load(pinned(checkpoint/f"rank-{rank}.pt",own["state_sha256"]),weights_only=True,map_location="cpu")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if (scheduler.last_epoch!=end or scheduler.T_max!=UPDATES or len(optimizer.state)!=len(adapter)
            or any(int(item["step"])!=end for item in optimizer.state.values())):
        raise ValueError("Restored optimizer ages or cosine horizon differ")
    from random import setstate
    setstate(state["python_rng"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["device_rng"])


def worker(args):
    import torch
    import torch.distributed as dist

    raw=pinned(args.plan,args.plan_sha).read_bytes()
    plan=json.loads(raw)
    if (plan["release_sha256"]!=RELEASE or plan["seed"]!=SEED or plan["horizon"]!=UPDATES
            or args.stop<=args.start or not 0<=args.start<args.stop<=UPDATES
            or plan["authorized_arms"].get(args.arm,0)<args.stop):
        raise ValueError("The published plan does not authorize this arm or contiguous dose")
    spec=json.loads(pinned(args.model_assets,plan["model_assets_sha256"]).read_bytes())
    actual_step,_=step_identity(plan)
    rank=int(os.environ["RANK"])
    if int(os.environ["WORLD_SIZE"])!=WORLD or torch.version.hip!=spec["hip"]:
        raise ValueError("Expected the qualified single-node eight-DCU runtime")
    own=device_identity(torch,rank,plan["node"])
    output=under(args.project,plan["output"])/args.arm
    expected_prefix,lock=cpu_lock(args.lock,plan["cpu_lock_sha256"])
    source=under(args.project,plan["release"])
    samples=schedule(args.project,source)
    verify_order(args.project,plan,samples)
    base=verify_model_files(spec)
    seed(SEED)
    torch.manual_seed(SEED)
    dist.init_process_group("nccl",timeout=timedelta(minutes=10))
    try:
        topology=gather(dist,own)
        health=torch.tensor(rank+1,device="cuda",dtype=torch.int64)
        dist.all_reduce(health)
        if len({row["pci"] for row in topology})!=WORLD or int(health)!=36:
            raise ValueError("All eight distinct ranks must participate in real reduction")
        checkpoint=output/f"checkpoint-{args.start:04d}"
        if args.start:
            prior=json.loads(pinned(args.previous, args.previous_sha).read_bytes())
            if prior["state"] not in TERMINALS or prior["step"]==actual_step:
                raise ValueError("Resume requires independent prior numbered terminal accounting")
            previous=json.loads(pinned(checkpoint/"attempt.json",args.previous_attempt_sha).read_bytes())
            if previous["step"]!=prior["step"] or previous["plan_sha256"]!=args.plan_sha or previous["arm"]!=args.arm:
                raise ValueError("Resume must bind the same arm and a checkpoint from the reconciled attempt")
            state=json.loads(pinned(checkpoint/"receipt.json",args.checkpoint_sha).read_bytes())
            for member,pin in state["adapter_files"].items():
                pinned(checkpoint/"adapter"/member,pin)
        processor,wrapped,ddp,adapter,frozen=load_model(spec,base,checkpoint/"adapter" if args.start else None)
        prefix=configure_prefix(processor)
        if list(prefix)!=expected_prefix:
            raise ValueError("The native Portuguese prefix differs from qualified CPU inputs")
        frozen_pin=parameters_sha(frozen)
        params=[param for _,param in adapter]
        optimizer=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=0.)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=UPDATES,eta_min=1e-5)
        if args.start:
            restore(torch,checkpoint,args.checkpoint_sha,args.start,args.plan_sha,plan["cpu_lock_sha256"],topology,
                    adapter,frozen,optimizer,scheduler,rank)
        attempt=output/"attempts"/actual_step
        intent={"step":actual_step,"plan_sha256":args.plan_sha,"arm":args.arm,"start":args.start,
                "stop":args.stop,"horizon":UPDATES,"initial_adapter_sha256":parameters_sha(adapter)}
        if rank==0:
            attempt.mkdir(parents=True)
            write(attempt/"intent.json",intent)
        dist.barrier()
        for index in range(args.start,args.stop):
            record=train_step(torch,dist,args.project,processor,prefix,wrapped,ddp,optimizer,scheduler,
                              params,samples,args.arm,index,rank,lock)
            step=index+1
            if rank==0:
                write(attempt/f"update-{step:04d}.json",record)
            if step in (1,args.stop) or step%32==0:
                if parameters_sha(frozen)!=frozen_pin:
                    raise ValueError("Frozen Whisper base changed")
                temporary=output/f".pending-{actual_step}-{step:04d}"
                save(torch,dist,temporary,args.plan_sha,plan["cpu_lock_sha256"],topology,step,
                     wrapped,adapter,frozen_pin,optimizer,scheduler,rank)
                if rank==0:
                    write(temporary/"attempt.json",intent)
                    temporary.rename(output/f"checkpoint-{step:04d}")
                dist.barrier()
        if rank==0:
            write(attempt/"result.json",dict(**intent,durable_step=args.stop,complete_formal_horizon=args.stop==UPDATES,
                adapter_sha256=parameters_sha(adapter),terminal_qualification=False))
    finally:
        dist.destroy_process_group()


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("plan",type=Path)
    p.add_argument("model_assets",type=Path)
    p.add_argument("lock",type=Path)
    p.add_argument("--plan-sha",required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int,required=True)
    p.add_argument("--checkpoint-sha")
    p.add_argument("--previous",type=Path)
    p.add_argument("--previous-sha")
    p.add_argument("--previous-attempt-sha")
    a=p.parse_args()
    authority=(a.checkpoint_sha,a.previous,a.previous_sha,a.previous_attempt_sha)
    if (a.start and not all(authority)) or (not a.start and any(authority)):
        p.error("Bind independent terminal and current checkpoint evidence to a resume")
    a.project=a.project.resolve(strict=True)
    worker(a)


if __name__=="__main__":
    main()
