"""Independently deserialize both Portuguese LoRA CP2s without model loading."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import cos, isclose, pi
from pathlib import Path
import random

from audio_release_preflight import checksum, pinned, under


ARMS = ("token-mean", "utterance-mean")


def hash_tensor(tensor):
    import torch
    return sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def read_checkpoint(torch, path, launch_receipt, rank_losses):
    from safetensors import safe_open

    receipt = json.loads(path.read_bytes())
    if (receipt["step"],receipt["next_occurrence"],receipt["accumulation_position"])!=(2,32,0):
        raise ValueError("Expected the exact complete second update and zero accumulation")
    if receipt["plan_sha256"]!=launch_receipt["execution_plan"] or len(receipt["ranks"])!=8:
        raise ValueError("Wrong execution plan or number of rank states")
    dirname=path.parent
    adapter_path=dirname/"adapter"
    for name,pin in receipt["adapter_files"].items():
        pinned(adapter_path/name,pin)
    tensors={}
    with safe_open(adapter_path/"adapter_model.safetensors",framework="pt",device="cpu") as safe:
        for name in safe.keys():
            value=safe.get_tensor(name)
            if not torch.isfinite(value).all() or value.ndim!=2 or 8 not in value.shape:
                raise ValueError("Adapter contains a nonfinite tensor or unexpected LoRA dimensions")
            tensors[name]=dict(shape=list(value.shape),dtype=str(value.dtype),sha256=hash_tensor(value),
                               nonzero=int(torch.count_nonzero(value)))
    if len(tensors)!=160 or not any(row["nonzero"] for name,row in tensors.items() if "lora_B" in name):
        raise ValueError("Expected all 160 LoRA tensors and real learned B updates")
    ranks=[]
    for rank,r in enumerate(receipt["ranks"]):
        if r["rank"]!=rank:
            raise ValueError("Rank state order differs from the native receipt")
        state=torch.load(pinned(dirname/f"rank-{rank}.pt",r["state_sha256"]),
                         map_location="cpu",weights_only=True)
        random.Random().setstate(state["python_rng"])
        torch.Generator(device="cpu").set_state(state["cpu_rng"])
        device_rng=state["device_rng"]
        if device_rng.dtype!=torch.uint8 or device_rng.ndim!=1 or not device_rng.numel():
            raise ValueError("GPU RNG is not a nonempty native byte tensor")
        scheduler=state["scheduler"]
        optimizer=state["optimizer"]
        expected_lr=1e-5+(1e-4-1e-5)*(1+cos(pi*2/2400))/2
        if (scheduler["last_epoch"]!=2 or scheduler["T_max"]!=2400 or len(optimizer["state"])!=160
                or len(optimizer["param_groups"])!=1 or
                not isclose(optimizer["param_groups"][0]["lr"],expected_lr,rel_tol=1e-10)):
            raise ValueError("Deserialized AdamW or cosine horizon/learning rate differs")
        optimizer_hash=sha256()
        for index, item in sorted(optimizer["state"].items()):
            for param in ("exp_avg","exp_avg_sq"):
                value=item[param]
                if not torch.isfinite(value).all():
                    raise ValueError("Deserialized optimizer moment is nonfinite")
                optimizer_hash.update(f"{index}:{param}:{hash_tensor(value)}\n".encode())
            if int(item["step"])!=2:
                raise ValueError("A trainable parameter has the wrong optimizer age")
        ranks.append(dict(rank=rank,optimizer_entries=len(optimizer["state"]),optimizer_moments_sha256=optimizer_hash.hexdigest(),
                          last_epoch=scheduler["last_epoch"],horizon=scheduler["T_max"],learning_rate=expected_lr,
                          optimizer_file_sha256=r["state_sha256"],cpu_rng_bytes=state["cpu_rng"].numel(),
                          hip_rng_bytes=device_rng.numel(),gpu_peak_allocated_bytes=r["peak_allocated_bytes"]))
    if len({item["optimizer_moments_sha256"] for item in ranks})!=1:
        raise ValueError("DDP ranks disagree on the final optimizer moments")
    return {
        "receipt_sha256":checksum(path),"tensor_count":len(tensors),"adapter_bytes_sha256":receipt["adapter_files"],
        "tensors":tensors,"rank_state":ranks,"topology":receipt["topology"],
        "durable_losses":rank_losses,"weight_payload_loaded":False,
    }


def consume(project,root):
    import torch

    if torch.cuda.device_count()!=0:
        raise ValueError("Independent checkpoint reader must not expose any DCU")
    launch=json.loads((root/"dispatch-receipt.json").read_bytes())
    outcome=json.loads((root/"controller-result.json").read_bytes())
    if outcome["result"]!="COMPLETE" or outcome["formal_training"] is not False or outcome["checkpoint_replay"] is not False:
        raise ValueError("An unfinished training arm cannot establish the two-arm comparison")
    final={}
    for arm in ARMS:
        terminal=json.loads((root/f"{arm}-native-terminal.json").read_bytes())
        current=outcome["completed"][arm]
        if terminal["native"]!=current["accounting"] or terminal["native"][2:4]!=["COMPLETED","0:0"]:
            raise ValueError("Exact original successful native accounting is required")
        cp=pinned(under(project,root/arm/"checkpoint-0002/receipt.json"),current["checkpoints"][1]["sha256"])
        rows=[{k:v for k,v in row.items() if k!="occurrences"} for row in current["result"]]
        final[arm]=read_checkpoint(torch,cp,launch,rows)
    if final["token-mean"]["topology"]!=final["utterance-mean"]["topology"]:
        raise ValueError("The measured comparison must use the same native rank topology")
    token=final["token-mean"]
    utterance=final["utterance-mean"]
    return {
        "execution_plan_sha256":launch["execution_plan"],"actual_native_steps":[outcome["completed"][arm]["accounting"] for arm in ARMS],
        "checkpoint_tensor_states_differ":token["adapter_bytes_sha256"]!=utterance["adapter_bytes_sha256"],
        "arms":final,"cards":0,"checkpoint_replay":False,"formal_training":False,
    }


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    project=args.project.resolve(strict=True)
    result=consume(project,under(project,args.root))
    output=under(project,args.output.parent)/args.output.name
    with output.open("x",encoding="utf-8") as child:
        json.dump(result,child,sort_keys=True,allow_nan=False)
        child.write("\n")
    print(json.dumps({"output_sha256":checksum(output),"cards":0,"complete_arms":len(result["arms"])}))


if __name__=="__main__":
    main()
