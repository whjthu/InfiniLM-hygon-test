"""Independently inspect the two native CP21 files in a new masked CPU process."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import socket
import sys

from contract import FRAMEWORK,LABEL,NODE,PARENT,REQUEST,RUN,need,verify_package
from pair import CP20,CP20_PIN,PROVIDER_SHA,pinned


def read_json(path,limit,want=None):
    raw,stamp=pinned(path,limit)
    need(want is None or stamp[1]==want,"EXACT_INDEPENDENT_INPUT_DIGEST")
    return json.loads(raw)


def check_payload(cp, original, item, implementation, arm, provider):
    contract=deepcopy(original["metadata"]["contract"])
    factor=.5 if arm=="half_rate" else 1.
    contract["identity"]["dependencies"]=provider.json_sha256(dict(
        original=contract["identity"]["dependencies"],diagnostic=implementation,arm=arm,factor=factor))
    need(set(cp)=={"metadata","state","rng","adapter_sha256","integrity_sha256"} and
         cp["metadata"]==provider.boundary_metadata(contract,21),"EXACT_EXPERIMENTAL_CP21_CONTRACT_AND_COORDINATE")
    need(cp["integrity_sha256"]==provider.tree_sha256({key:value for key,value in cp.items() if key!="integrity_sha256"})
         and cp["adapter_sha256"]==provider.tree_sha256(cp["state"]["trainable"])==item["ending_adapter_SHA256"]
         and provider.tree_sha256(cp["rng"])==item["ending_RNG_SHA256"]
         and provider.tree_sha256(original["state"])==item["starting_state_SHA256"]
         and provider.tree_sha256(original["rng"])==item["starting_RNG_SHA256"]
         and original["adapter_sha256"]==item["starting_adapter_SHA256"]!=cp["adapter_sha256"],
         "EXACT_INDEPENDENT_NATIVE_CP21_STATE_AND_RNG_FINGERPRINTS")
    before,after=(payload["state"]["optimizer"]["param_groups"] for payload in (original,cp))
    need(before==after and item["applied_lr"]==[entry["lr"]*factor for entry in before]
         and cp["state"]["optimizer_parameter_names"]==original["state"]["optimizer_parameter_names"]
         and set(cp["state"]["optimizer"]["state"])==set(original["state"]["optimizer"]["state"]),
         "EXACT_SAVED_MUON_GROUPS_NAMED_MEMBERSHIP_AND_RATES_RESTORED")
    return dict(global_step=21,adapter_SHA256=cp["adapter_sha256"],
                optimizer_SHA256=provider.tree_sha256(cp["state"]["optimizer"]),
                rng_SHA256=provider.tree_sha256(cp["rng"]),device_state_applied=False)


def main(args):
    step=os.environ.get("SLURM_STEP_ID","")
    need(step.isdecimal() and os.environ.get("SLURM_JOB_ID")==PARENT
         and socket.gethostname().split(".",1)[0]==NODE
         and os.environ.get("SLURM_STEP_GPUS") in (None,"","(null)")
         and os.environ.get("SLURM_GPUS_ON_NODE") in (None,"","0")
         and all(os.environ.get(key)=="-1" for key in ("CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES"))
         and any("job_"+PARENT+"/step_"+step+"/" in row+"/" for row in Path("/proc/self/cgroup").read_text().splitlines()),
         "EXACT_NEW_OWNED_ZERO_GRES_CP21_AUDIT")
    root=Path(RUN)
    verify_package(root/"src",args.manifest_sha)
    term=read_json(root/"independent-terminal.json",16384,args.terminal_sha)
    need(term["request_id"]==REQUEST and term["independent_release"] is True and term["passed"] is True
         and term["planned_updates"]==term["completed_updates"]==2,"EXACT_ORIGINAL_SUCCESSFUL_TWO_ARM_TERMINAL_AND_POST")
    native=term["native"]
    gpu=native["actual_GPU_step"]
    actual=PARENT+"."+step
    need(actual!=gpu and term["native"]["summary_pin"]["path"].startswith(str(root)+"/"),
         "EXACT_DISTINCT_READONLY_AUDIT_STEP")
    location=root/"outputs/hunyuanvideo-1.5/train"/LABEL/"step21-paired"
    summary=read_json(location/"summary.json",32768,native["summary_pin"]["SHA256"])
    implementation=summary["diagnostic_source"]
    need(implementation["request"]==REQUEST and implementation["actual_gpu_step"]==gpu and
         summary["valid_arms"]==2 and summary["nominal_training_steps"]==25,"EXACT_REAL_TWO_ARM_GUEST_IDENTITY")
    source=Path(FRAMEWORK)/"generation/src"
    helper=source/"gencuda/hunyuanvideo_resume_checkpoint.py"
    need(sha256(pinned(helper,128<<10)[0]).hexdigest()==PROVIDER_SHA,"EXACT_ORIGINAL_NATIVE_CP_READER")
    sys.path.insert(0,str(source))
    from gencuda import hunyuanvideo_resume_checkpoint as provider
    import torch
    need(Path(provider.__file__)==helper and torch.cuda.is_initialized() is False,"EXACT_CPU_READBACK_PROVIDER")
    def reject(*_args,**_kwargs):
        raise PermissionError("NO_DEVICE_INITIALIZATION_IN_CP21_READER")
    torch.cuda._lazy_init=reject
    pinned(CP20,CP20_PIN[0],CP20_PIN)
    original=provider.load_checkpoint(CP20)
    need(original["metadata"]["global_optimizer_step"]==20,"EXACT_ORIGINAL_CP20_STEP")
    reports={}
    for arm in ("native_rate","half_rate"):
        item=summary["arms"][arm]
        record_pin=native["arms"][arm]["result_pin"]["SHA256"]
        need(read_json(location/arm/"result.json",16384,record_pin)==item,"EXACT_ORIGINAL_SEALED_ARM_REPORT")
        path=location/arm/"checkpoint-21/state.pt"
        stamp=(item["checkpoint_bytes"],item["checkpoint_SHA256"])
        pinned(path,32<<20,stamp)
        reports[arm]=dict(check_payload(provider.load_checkpoint(path),original,item,implementation,arm,provider),
                          checkpoint_SHA256=stamp[1],checkpoint_bytes=stamp[0])
        pinned(path,32<<20,stamp)
    pinned(CP20,CP20_PIN[0],CP20_PIN)
    need(torch.cuda.is_initialized() is False and reports["native_rate"]["adapter_SHA256"]!=reports["half_rate"]["adapter_SHA256"],
         "EXACT_DISTINCT_ARM_ADAPTERS_WITH_NO_DEVICE_INITIALIZATION")
    return dict(request=REQUEST,actual_zero_GRES_step=actual,original_GPU_step=gpu,independent_CP21_files=2,
                actual_optimizer_updates=0,device_restore_verified=False,arms=reports,passed=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-sha",required=True)
    parser.add_argument("--terminal-sha",required=True)
    print(json.dumps(main(parser.parse_args()),sort_keys=True,allow_nan=False))
