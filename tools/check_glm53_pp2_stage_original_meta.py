"""Bind actual original rank 0 and 32 tensor shapes to the pinned HF stages."""

from argparse import ArgumentParser
import json
from math import prod
import os
from pathlib import Path

import torch
from torch import distributed as dist

from glm53_original_hf_pipeline_stage import Stage
from materialize_glm53_pp2_ep32_rank_weights import SNAPSHOT_SHA, read
from train_glm53_pp2_ep32_two_updates import RANK_MAP_SHA


def run(model,plan,out,port):
    if torch.cuda.device_count() or not os.environ.get("SLURM_STEP_ID","").isdecimal():
        raise ValueError("Original stage metadata binding is a real zero-DCU test")
    torch.set_num_threads(1)
    snapshot=read(model/"snapshot-manifest.json",SNAPSHOT_SHA)
    cfg=read(model/"config.json",snapshot["official_metadata"]["config.json"])
    inventory=read(plan/"manifest.json",RANK_MAP_SHA)
    if inventory["logical_tensors"]!=59585 or inventory["global_mtp_members"]!=791:
        raise ValueError("The original released model inventory must remain complete")
    dist.init_process_group("gloo",init_method=f"tcp://127.0.0.1:{port}",rank=0,world_size=1)
    report=[]
    try:
        for rank in (0,32):
            coordinate=inventory["ranks"][rank]
            raw={}
            for role in ("replicated","routed"):
                subset=coordinate[role]
                for item in read(plan/subset["path"],subset["sha256"]):
                    bytes_per=item["bytes"]//prod(item["shape"])
                    if bytes_per not in (2,4) or item["name"] in raw:
                        raise ValueError("Unexpected tensor metadata or duplicate same-rank input")
                    raw[item["name"]]=torch.empty(item["shape"],device="meta",dtype=torch.bfloat16 if bytes_per==2 else torch.float32)
            module=Stage(cfg,raw,rank,dist.group.WORLD)
            trained=[name for name,p in module.named_parameters() if p.requires_grad]
            if len(trained)!=4*len(module.layers) or not all("lora_" in name for name in trained):
                raise ValueError("Adapter ownership is not identical to the official restricted SFT scope")
            report.append({"rank_example":rank,"resident_weight_names":len(raw),
                    "decoder_span":[module.lo,module.hi],"trainable_adapter_tensors":len(trained),
                    "original_mtp_tensor_names_for_rank":coordinate["mtp_tensors"]})
    finally:
        dist.destroy_process_group()
    with out.open("x",encoding="utf-8") as stream:
        json.dump({"step":os.environ["SLURM_JOB_ID"]+"."+os.environ["SLURM_STEP_ID"],
               "test":"actual_original_nonallocating_meta_shape_assignment","input_payload_bytes_loaded":0,
               "model_forward_updates":0,"meta_stage_layouts":report},stream,sort_keys=True)
        stream.write("\n")


def main():
    cli=ArgumentParser(description=__doc__)
    for n in ("model","plan","output"):
        cli.add_argument("--"+n,type=Path,required=True)
    cli.add_argument("--port",type=int,required=True)
    a=cli.parse_args()
    run(a.model,a.plan,a.output,a.port)


if __name__=="__main__":
    main()
