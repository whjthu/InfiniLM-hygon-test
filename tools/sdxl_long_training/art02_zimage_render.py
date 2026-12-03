"""Freeze and consume matched BF16 latents for ART-02 native paired image generation."""

from argparse import ArgumentParser
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from art02_paired_eval import ARMS, prompts_and_noise, read_frozen
from data import digest, write
from zimage_native_sft import configure_runtime_cache, pinned_json, use_original_module


SHAPE = (1,16,64,64)
ELEMENTS = 16*64*64
BYTES = 2*ELEMENTS
NOISE_SIGNATURE = ("shape","seed","rand_device","rand_torch_dtype","device","torch_dtype")


def write_jsonl(handle, row):
    handle.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")


def freeze(prompts, prompt_sha, directory, count):
    import numpy as np

    plan = read_frozen(prompts,prompt_sha)
    if (len(plan)!=count or len({row["id"] for row in plan})!=count or len({row["seed"] for row in plan})!=count
            or any(set(row)!={"id","prompt","seed"} for row in plan)
            or directory.exists() or directory.is_symlink()):
        raise ValueError("Expected the full unique prompt-only roster and a fresh shared output")
    with TemporaryDirectory(dir=directory.parent,prefix=".art02-latent-") as temp:
        staged = Path(temp)/"latents"
        staged.mkdir(mode=0o700)
        binary = staged/"latents.bin"
        index = staged/"latents.jsonl"
        with binary.open("xb") as data,index.open("x",encoding="utf-8",newline="\n") as roster:
            for offset,row in enumerate(plan):
                source = np.random.Generator(np.random.PCG64(row["seed"]))
                values = source.standard_normal(ELEMENTS,dtype=np.float32).astype("<f4")
                bits = values.view("<u4")
                reduced = ((bits+0x7fff+((bits>>16)&1))>>16).astype("<u2")
                if np.any((reduced&0x7f80)==0x7f80):
                    raise ValueError("The provided noise must quantize to finite BF16")
                raw = reduced.tobytes()
                data.write(raw)
                write_jsonl(roster,dict(id=row["id"],seed=row["seed"],offset=offset*BYTES,
                                        latent_sha256=sha256(raw).hexdigest()))
        receipt = dict(schema=1,prompt_sha256=prompt_sha,noise_sha256=digest(index),binary_sha256=digest(binary),
                       numpy_version=np.__version__,shape=list(SHAPE),dtype="BF16 little endian",
                       rows=count,bytes=binary.stat().st_size)
        write(staged/"receipt.json",receipt)
        staged.rename(directory)
    return receipt


def native_render(pipe, torch, row, raw, expected):
    if tuple(inspect.signature(pipe.generate_noise).parameters)!=NOISE_SIGNATURE or sha256(raw).hexdigest()!=expected:
        raise ValueError("The original native noise signature or data has changed")
    previous = vars(pipe).get("generate_noise")
    overridden = "generate_noise" in vars(pipe)
    witnessed = []

    def frozen(shape,seed=None,rand_device="cpu",rand_torch_dtype=None,device=None,torch_dtype=None):
        destination = torch.device(device if device is not None else pipe.device)
        if (witnessed or tuple(shape)!=SHAPE or seed!=row["seed"] or destination.type!="cuda"
                or rand_torch_dtype not in (None,torch.float32) or (torch_dtype or pipe.torch_dtype)!=torch.bfloat16):
            raise ValueError("The native path asked for a different seed, shape, precision or device")
        tensor = torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).reshape(SHAPE).to(destination)
        observed = sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
        if observed!=expected:
            raise ValueError("The native device received different noise bytes")
        witnessed.append(observed)
        return tensor

    pipe.generate_noise = frozen
    try:
        with torch.inference_mode():
            image = pipe(prompt=row["prompt"],seed=row["seed"],rand_device="cuda",height=512,width=512,
                         num_inference_steps=8,cfg_scale=1.0)
        if witnessed!=[expected] or image.size!=(512,512):
            raise ValueError("The native renderer did not consume the frozen 512-pixel latent")
        return image.convert("RGB")
    finally:
        if overridden:
            pipe.generate_noise = previous
        else:
            del pipe.generate_noise


def render(a):
    os.environ["RANK"] = str(a.index)
    configure_runtime_cache()
    import torch
    from safetensors.torch import load_file

    if os.environ.get("SLURM_JOB_ID")!=a.parent or torch.cuda.device_count()!=1 or not torch.version.hip:
        raise ValueError("Expected one owned native HIP device")
    torch.cuda.set_device(0)
    cfg = pinned_json(a.recipe,a.recipe_sha)
    original = cfg["weights_manifest_sha256"]
    proof = pinned_json(a.checkpoint/"complete.json",a.checkpoint_manifest_sha)
    adapter = a.checkpoint/"adapter-state.safetensors"
    candidate_sha = proof["members"][adapter.name]
    if proof["step"]!=cfg["updates"] or digest(adapter)!=candidate_sha:
        raise ValueError("The candidate must be the exact final model checkpoint")
    noise = a.noise/"latents.jsonl"
    manifest = pinned_json(a.noise/"receipt.json",a.noise_receipt_sha)
    binary = a.noise/"latents.bin"
    if (manifest["shape"]!=list(SHAPE) or manifest["prompt_sha256"]!=a.prompt_sha
            or manifest["bytes"]!=BYTES*a.count or digest(binary)!=manifest["binary_sha256"]):
        raise ValueError("The frozen BF16 latent bank differs")
    plan, roster = prompts_and_noise(a.prompts,a.prompt_sha,noise,manifest["noise_sha256"],a.count)
    if not 0 <= a.index < a.shards <= a.count:
        raise ValueError("Wrong planned shard index")
    assigned = list(zip(plan[a.index::a.shards],roster[a.index::a.shards],strict=True))
    out = a.output/f"shard-{a.index:03d}"
    out.mkdir(mode=0o700)
    native = use_original_module(cfg,SimpleNamespace(device=torch.device("cuda",0))).eval()
    parameters = {name:value for name,value in native.named_parameters() if value.requires_grad}
    if len(parameters)!=476 or sum(p.numel() for p in parameters.values())!=9922560:
        raise ValueError("Unexpected original adapter scope")
    b_factors = [value for name,value in parameters.items() if "lora_B" in name]
    if not b_factors or any(bool(torch.count_nonzero(value)) for value in b_factors):
        raise ValueError("The native base initial domain adapter must have exactly zero effect")
    counts = {}
    pins = {}
    for arm in ARMS:
        if arm=="candidate":
            state = load_file(str(adapter),device="cpu")
            if parameters.keys()!=state.keys():
                raise ValueError("Candidate adapter tensors differ")
            with torch.no_grad():
                for name,target in parameters.items():
                    if target.shape!=state[name].shape or target.dtype!=state[name].dtype:
                        raise ValueError("Candidate adapter precision or shape differs")
                    target.copy_(state[name])
        records = out/f"{arm}.jsonl"
        counts[arm]=0
        with records.open("x",encoding="utf-8",newline="\n") as stream,binary.open("rb") as source:
            for case, witness in assigned:
                item = dict(id=case["id"],seed=case["seed"],status="failed")
                try:
                    source.seek(witness["offset"])
                    raw = source.read(BYTES)
                    picture = native_render(native.pipe,torch,case,raw,witness["latent_sha256"])
                    name = f"{arm}-{case['id']}.png"
                    with (out/name).open("xb") as image:
                        picture.save(image,format="PNG")
                    item.update(status="ok",file=name,image_sha256=digest(out/name),latent_sha256=witness["latent_sha256"])
                    counts[arm]+=1
                except (RuntimeError,ValueError,OSError) as error:
                    item.update(error=type(error).__name__)
                write_jsonl(stream,item)
                stream.flush()
        pins[arm]=digest(records)
    write(out/"receipt.json",dict(schema=1,checkpoint_sha256=candidate_sha,foundation_sha256=original,
         prompt_sha256=a.prompt_sha,noise_sha256=manifest["noise_sha256"],index=a.index,shards=a.shards,
         planned_ids=[case["id"] for case,_ in assigned],gold_read=False,width=512,height=512,steps=8,
         guidance=1.0,rows_sha256=pins,counts=counts))
    if any(counts[arm]==0 for arm in ARMS):
        raise RuntimeError("A whole arm failed; its complete denominator remains frozen")


def main():
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage",required=True)
    setup = sub.add_parser("freeze")
    execute = sub.add_parser("render")
    for part in (setup,execute):
        part.add_argument("prompts",type=Path)
        part.add_argument("output",type=Path)
        part.add_argument("--prompt-sha",required=True)
        part.add_argument("--count",type=int,default=512)
    for key in ("recipe","checkpoint","noise"):
        execute.add_argument(key,type=Path)
    for key in ("parent","recipe-sha","checkpoint-manifest-sha","noise-receipt-sha"):
        execute.add_argument("--"+key,required=True)
    execute.add_argument("--index",type=int,default=0)
    execute.add_argument("--shards",type=int,default=1)
    a = p.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from training_pipeline_contracts import need_shared_storage
    need_shared_storage(a.output.parent.resolve(strict=True))
    if a.stage=="freeze":
        print(json.dumps(freeze(a.prompts,a.prompt_sha,a.output,a.count),sort_keys=True))
    else:
        render(a)


if __name__=="__main__":
    main()
