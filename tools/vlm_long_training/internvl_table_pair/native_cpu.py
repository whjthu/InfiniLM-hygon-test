"""No-card native Swift input proof for both isolated InternVL training arms."""

from argparse import ArgumentParser
from hashlib import sha256
import importlib.metadata
from itertools import islice
import json
import os
from pathlib import Path
import sys

from prepare import ACCUMULATION, HORIZON, MODEL_BYTES, WORLD


def contents(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in islice(f, 4)]


def body_hash(tensor):
    value=tensor.detach().cpu().contiguous()
    return sha256(value.numpy().tobytes()).hexdigest()


def run(a):
    if any(os.environ.get(k, "") not in ("","-1") for k in ("CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES")):
        raise ValueError("This processor test requires zero GPU visibility")
    for forbidden in a.blind:
        if forbidden.exists():
            raise ValueError("An evaluation path is visible inside the training container")
    m=json.loads(a.model_index.read_bytes())
    for name,size in m.items():
        path=a.model/name
        if not path.is_file() or path.stat().st_size!=size:
            raise ValueError(f"Original model bound member is missing: {name}")
    if len(m)!=17 or sum(m.values())!=MODEL_BYTES:
        raise ValueError("Incorrect isolated model inventory")

    import torch
    from swift.model import get_model_processor
    from swift.template import get_template

    torch.set_num_threads(2)
    denied=[]
    def audit(event,args):
        if ((event=="open" and isinstance(args[0],(str,bytes)) and str(args[0]).endswith(".safetensors"))
                or event=="socket.connect"):
            denied.append(event)
            raise PermissionError("The native probe is processor-only and offline")
    sys.addaudithook(audit)
    model,processor=get_model_processor(str(a.model),model_type="internvl",load_model=False,
                                       download_model=False,device_map="cpu",attn_impl="sdpa",torch_dtype=torch.bfloat16)
    if model is not None or processor.model_meta.template!="internvl_hf":
        raise ValueError("The original InternVL HF processor path did not resolve")
    template=get_template(processor,template_type=None,max_length=4096,max_pixels=262144,
                          padding_side="right",padding_free=False,truncation_strategy="raise")
    template.set_mode("train")
    roles=[]
    for arm,path in zip(("candidate","control"),a.arms,strict=True):
        d={}
        for split in ("train","dev"):
            encoded=[]
            for row in contents(path/f"{split}.jsonl"):
                batch=template.data_collator([template.encode(row)])
                ids=batch["input_ids"]
                labels=batch["labels"]
                pixels=batch["pixel_values"]
                if ids.shape[-1]>4096 or not ((labels!=-100).any()) or not torch.isfinite(pixels).all():
                    raise ValueError("The actual Swift batch loses supervision or violates input context")
                encoded.append({"id_sha256":sha256(str(row["id"]).encode()).hexdigest(),
                    "media_sha256":sha256(Path(row["images"][0]).read_bytes()).hexdigest(),
                    "pixel_sha256":body_hash(pixels.float()),"pixel_shape":list(pixels.shape),
                    "ids_sha256":body_hash(ids),"labels_sha256":body_hash(labels),
                    "tokens":ids.shape[-1],"label_tokens":int((labels!=-100).sum().item())})
            if len(encoded)!=4:
                raise ValueError("Missing fixed read-only sample from one split")
            d[split]=encoded
        roles.append(d)
    for split in ("train","dev"):
        for x,y in zip(roles[0][split],roles[1][split],strict=True):
            if any(x[n]!=y[n] for n in ("id_sha256","media_sha256","pixel_sha256","pixel_shape")):
                raise ValueError("Actual Swift did not consume identical image preprocessing")
            if split=="dev" and x!=y:
                raise ValueError("Common dev rows differ after native encoding")
            if split=="train" and x["ids_sha256"]==y["ids_sha256"]:
                raise ValueError("The candidate and control training objectives collapsed in Swift")
    if denied or torch.cuda.is_initialized():
        raise ValueError("Unexpected device, model or network activity during the processor check")
    return {"schema":1,"node":os.environ["SLURMD_NODENAME"],"step":os.environ["SLURM_JOB_ID"]+"."+os.environ["SLURM_STEP_ID"],
        "providers":{p:importlib.metadata.version(p) for p in ("ms-swift","transformers","tokenizers")},
        "template":processor.model_meta.template,"planned_world":WORLD,"planned_accumulation":ACCUMULATION,"planned_batch":WORLD*ACCUMULATION,
        "planned_horizon":HORIZON,"actual_template_cases":16,"native_results":roles,"actual_gpu":0,
        "actual_model_weight_payload_bytes":0,"blind_paths_invisible":len(a.blind)}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--model-index",type=Path,required=True)
    p.add_argument("--arms",nargs=2,type=Path,required=True)
    p.add_argument("--blind",nargs=2,type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a),sort_keys=True),flush=True)
