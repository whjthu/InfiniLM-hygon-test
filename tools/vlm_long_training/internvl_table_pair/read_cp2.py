"""Independently open both newly finished InternVL CP2 adapter, AdamW, scheduler and RNG states."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path


def digest(path):
    h=sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):
            h.update(b)
    return h.hexdigest()


def inspect(root):
    import numpy as np
    import torch
    from safetensors import safe_open

    if torch.cuda.is_initialized():
        raise ValueError("Independent CP2 reader must use the CPU")
    proof=json.loads((root/"train-result.json").read_bytes())
    witness=json.loads((root/"scheduler-witness.json").read_bytes())
    p=Path(proof["checkpoint"]).resolve(strict=True)
    expected=(root/"model-output/checkpoint-2").resolve()
    if (p!=expected or proof["step"]!=2 or proof["phase"]!="qualification_completed"
            or (witness["horizon"],witness["validation_updates"],witness["world_size"],witness["gradient_accumulation"])
              !=(1024,2,8,16)):
        raise ValueError("This is not a completed exact 8-GPU CP2 proof from the horizon-1024 run")
    update=proof["parameter_update"]
    if (update["started_global_step"]!=0 or update["global_step"]!=2 or update["initial_sha256"]==update["final_sha256"]
            or update["tensors"]!=504):
        raise ValueError("The native before/after LoRA witness is absent or unchanged")
    trainer=json.loads((p/"trainer_state.json").read_bytes())
    if trainer.get("global_step")!=2 or trainer.get("max_steps")!=1024:
        raise ValueError("Native checkpoint horizon or actual step differs")
    scheduler=torch.load(p/"scheduler.pt",map_location="cpu",weights_only=True)
    if scheduler["last_epoch"]!=2:
        raise ValueError("Actual scheduler did not preserve CP2")
    adam=torch.load(p/"optimizer.pt",map_location="cpu",weights_only=True)
    counts={"objects":len(adam["state"]),"tensors":0,"positive_steps":0}
    for state in adam["state"].values():
        if float(state["step"])>0:
            counts["positive_steps"]+=1
        for k in ("exp_avg","exp_avg_sq"):
            tensor=state[k]
            if not torch.isfinite(tensor).all():
                raise ValueError("Non-finite saved AdamW moments")
            counts["tensors"]+=1
    if counts["objects"]!=504 or counts["positive_steps"]!=504:
        raise ValueError("Not all 504 actual LoRA parameters have updated optimizer state")
    adapter=p/"adapter_model.safetensors"
    with safe_open(adapter,framework="pt",device="cpu") as sf:
        keys=sorted(sf.keys())
        if len(keys)!=504 or any("lora_" not in key or any(v in key.lower() for v in ("vision_tower","visual.","multi_modal_projector")) for key in keys):
            raise ValueError("Unexpected LoRA scope in the original CP2")
        for key in keys:
            if not torch.isfinite(sf.get_tensor(key)).all():
                raise ValueError("Non-finite independently reloaded adapter values")
    # Transformers also saves NumPy's trusted uint32 MT19937 state in each rank's RNG file.
    allowed=[np.ndarray,np.dtype,type(np.dtype(np.uint32)),(np._core.multiarray._reconstruct,"numpy.core.multiarray._reconstruct"),
             np._core.multiarray._reconstruct]
    rng={}
    for rank in range(8):
        item=p/f"rng_state_{rank}.pth"
        with torch.serialization.safe_globals(allowed):
            value=torch.load(item,map_location="cpu",weights_only=True)
        if not {"python","numpy","cpu","cuda"} <= value.keys() or not isinstance(value["cpu"],torch.Tensor):
            raise ValueError("Rank RNG state does not cover all original random generators")
        rng[str(rank)]=digest(item)
    losses=[json.loads(line) for line in (root/"loss.jsonl").read_text(encoding="utf-8").splitlines()]
    loss={r["global_step"]:r["loss"] for r in losses if "loss" in r}
    if set(loss)!={1,2} or not all(map(isfinite,loss.values())):
        raise ValueError("Two finite native training losses were not preserved")
    return {"slurm_step":proof["slurm"],"initial_sha256":update["initial_sha256"],"final_sha256":update["final_sha256"],
        "checkpoint":str(p),"opened_lora":len(keys),"opened_optimizer":counts,"rng_sha256_by_rank":rng,"native_loss":loss,
        "files":{name:digest(p/name) for name in ("adapter_model.safetensors","optimizer.pt","scheduler.pt","trainer_state.json")}}


def paired(candidate, control):
    c,k=inspect(candidate),inspect(control)
    if c["initial_sha256"]!=k["initial_sha256"] or c["slurm_step"]==k["slurm_step"]:
        raise ValueError("The two native arms lack equal initialization and independent Slurm steps")
    return {"candidate":c,"control":k,"same_initial_adapter":True,"independent_CP2":True,
            "resumed_update_executed":False,"effect_quality_evaluated":False}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--control",type=Path,required=True)
    p.add_argument("--receipt",type=Path,required=True)
    a=p.parse_args()
    proof=paired(a.candidate,a.control)
    with a.receipt.open("x") as f:
        json.dump(proof,f,sort_keys=True,allow_nan=False)
        f.write("\n")
    print(json.dumps({"candidate":proof["candidate"]["slurm_step"],"control":proof["control"]["slurm_step"],
        "independent_CP2":True,"receipt_sha256":digest(a.receipt)},sort_keys=True))
