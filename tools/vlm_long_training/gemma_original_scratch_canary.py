"""Build metadata only, then run two full-parameter original Gemma updates."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory


METADATA = {
    "added_tokens.json", "chat_template.json", "config.json", "generation_config.json",
    "preprocessor_config.json", "processor_config.json", "special_tokens_map.json",
    "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
}
PARTS = {
    "text": "model.language_model.",
    "vision": "model.vision_tower.",
    "projector": "model.multi_modal_projector.",
}
CONFIG_SHA = "9059f680f4dbd1957f35cb44b9fdd6948f4792db7a7a35ee353ea42e68adf7ff"
RUNTIME_SHA = "952ff1edb09a284cd43582007443c142c36c12917e18a4ac8753a6369171ef11"
WORLD, STEPS, ACCUMULATION = 8, 2, 2


def digest(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    sha = sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        sha.update(block)
    return sha.hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def write(path, value):
    with path.open("xb") as stream:
        stream.write(json_bytes(value))


def pinned(path, expected):
    if not re.fullmatch(r"[a-f0-9]{64}", expected) or digest(path) != expected:
        raise ValueError(f"Unexpected bytes in {path.name}")
    return json.loads(path.read_bytes())


def shared(path):
    kind = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "--target", str(path)], text=True).strip()
    if kind not in {"afs", "openafs", "nfs", "nfs4"}:
        raise ValueError(f"Use remote shared storage for {path.name}")


def sample_plan(data_root, source_sha, project, count):
    source = pinned(data_root / "data.json", source_sha)
    if source["source"] != "VizWiz VQA" or source["model_key"] != "gemma":
        raise ValueError("Expected the frozen Gemma/VizWiz training input")
    train = data_root / "train.jsonl"
    if digest(train) != source["jsonl_sha256"]["train"]:
        raise ValueError("Original training JSONL changed")
    media = pinned(data_root / "media.json", source["media_sha256"])
    rows, keys, hashes = [], set(), set()
    with train.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            image, = row["images"]
            if image in keys:
                continue
            path = Path(image).resolve(strict=True)
            record = media[image]
            question, response = row["messages"]
            if (not path.is_relative_to(project) or record["split"] != "train" or
                    [question["role"], response["role"]] != ["user", "assistant"] or
                    not question["content"].startswith("<image>\n") or not response["content"].strip()):
                raise ValueError("Expected a single published training image and a valid answer")
            pin = record["sha256"]
            if pin in hashes or digest(path) != pin:
                raise ValueError("Repeated or changed training image bytes")
            rows.append({"image": str(path), "image_sha256": pin, "id": record["asset_id"],
                         "question": question["content"].removeprefix("<image>\n"), "answer": response["content"]})
            keys.add(image)
            hashes.add(pin)
            if len(rows) == count:
                break
    if len(rows) != count or len({row["id"] for row in rows}) != count:
        raise ValueError("Not enough unique original training items")
    return rows


def prepare(project, original, binding_file, binding_sha, data, data_sha, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    root = project.resolve(strict=True)
    for path in (original, data, output.parent):
        if not path.resolve(strict=True).is_relative_to(root):
            raise ValueError("Assets and output must be inside the shared project")
        shared(path)
    binding = pinned(binding_file, binding_sha)
    if (binding["model"] != "Gemma-3-4B-IT" or
            binding["files"]["config.json"]["SHA256"] != CONFIG_SHA or
            Path(binding["target_model_directory"]).resolve() != original.resolve()):
        raise ValueError("Expected the exact published Gemma-3-4B-IT metadata")
    samples = sample_plan(data, data_sha, root, WORLD * STEPS * ACCUMULATION)
    with TemporaryDirectory(dir=output.parent, prefix=".gemma-scratch-") as tmp:
        stage = Path(tmp)/"canary"
        meta = stage/"metadata"
        meta.mkdir(parents=True)
        pins = {}
        for name in sorted(METADATA):
            member = original/name
            if member.is_symlink():
                raise ValueError(f"Unexpected original metadata symlink: {name}")
            raw = member.read_bytes()
            expected = binding["files"][name]
            if len(raw) != expected["bytes"] or sha256(raw).hexdigest() != expected["SHA256"]:
                raise ValueError(f"Original metadata mismatch: {name}")
            (meta/name).write_bytes(raw)
            pins[name] = expected["SHA256"]
        write(stage/"canary.json", dict(schema=1, prepare_data_sha256=data_sha, model_binding_sha256=binding_sha,
              metadata=pins, samples=samples, world=WORLD, steps=STEPS, accumulation=ACCUMULATION))
        stage.rename(output)
    return digest(output/"canary.json")


def validate_plan(path, plan_sha):
    plan = pinned(path/"canary.json", plan_sha)
    meta = path/"metadata"
    if (plan["metadata"].keys() != METADATA or {p.name for p in meta.iterdir()} != METADATA or
            plan["metadata"]["config.json"] != CONFIG_SHA or
            (plan["world"], plan["steps"], plan["accumulation"]) != (WORLD, STEPS, ACCUMULATION) or
            len(plan["samples"]) != WORLD * STEPS * ACCUMULATION):
        raise ValueError("The scratch input bundle must contain only original metadata and its fixed input schedule")
    for name, sha in plan["metadata"].items():
        if (meta/name).is_symlink() or digest(meta/name) != sha:
            raise ValueError(f"Changed scratch metadata: {name}")
    return plan


def encode(processor, row, model_config, torch):
    from PIL import Image

    path = Path(row["image"])
    if digest(path) != row["image_sha256"]:
        raise ValueError("The selected image changed")
    with Image.open(path) as img:
        image = img.convert("RGB")
    messages = [{"role":"user", "content":[{"type":"image"},{"type":"text","text":row["question"]}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    complete = processor.apply_chat_template(messages + [{"role":"assistant", "content":[{
                  "type":"text", "text":row["answer"]}]}], tokenize=False, add_generation_prompt=False)
    options = dict(images=[[image]], add_special_tokens=False, truncation=False,
                   do_pan_and_scan=False, return_mm_token_type_ids=True, return_tensors="pt")
    prefix = processor(text=[prompt], **options)["input_ids"]
    output = dict(processor(text=[complete], **options))
    ids = output["input_ids"]
    tokens = ids.shape[1]
    cut = prefix.shape[1]
    if (not 0 < cut < tokens <= 512 or not torch.equal(prefix, ids[:, :cut]) or
            int((ids == model_config.image_token_index).sum().item()) != model_config.mm_tokens_per_image or
            output["pixel_values"].shape[0] != 1):
        raise ValueError("Expected original image-token count, a full assistant suffix and at most 512 tokens")
    output = {key: output[key] for key in ("input_ids", "attention_mask", "token_type_ids", "pixel_values")}
    output["labels"] = ids.clone()
    output["labels"][:, :cut] = -100
    return output, tokens-cut


def witnesses(params, pick):
    result = {}
    for part, name in pick.items():
        tensor = params[name].detach().reshape(-1)
        offset = max(0, (tensor.numel()-64)//2)
        result[part] = tensor[offset:offset+64].to(device="cpu").clone()
    return result


def worker(runtime_path, bundle, plan_sha, output, parent, node):
    job = os.environ.get("SLURM_JOB_ID")
    step = os.environ.get("SLURM_STEP_ID", "")
    if job != parent or not step.isdecimal():
        raise ValueError("Worker must run inside the requested native Slurm step")
    roster = subprocess.check_output(["scontrol","show","hostnames",os.environ["SLURM_STEP_NODELIST"]],
                                     text=True).splitlines()
    if roster != [node]:
        raise ValueError("Worker node differs from the exact Slurm request")
    runtime = pinned(runtime_path, RUNTIME_SHA)
    plan = validate_plan(bundle, plan_sha)
    shared(bundle)
    shared(output.parent)
    source = Path(__file__).resolve()
    cache = output.parent/f"{output.name}-cache"
    for name in ("miopen-db", "miopen-kernels", "xdg", "hf"):
        (cache/name).mkdir(parents=True, exist_ok=True)
    env = {
        "PYTHONPATH":":".join(runtime["pythonpath"]), "OMP_NUM_THREADS":"1", "PYTHONNOUSERSITE":"1",
        "HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1", "HOME":str(cache),
        "HF_HOME":str(cache/"hf"), "XDG_CACHE_HOME":str(cache/"xdg"),
        "MIOPEN_USER_DB_PATH":str(cache/"miopen-db"), "MIOPEN_CUSTOM_CACHE_DIR":str(cache/"miopen-kernels"),
    }
    image_dirs = sorted({str(Path(row["image"]).parent) for row in plan["samples"]})
    bind = [f"{path}:{path}:ro" for path in (source, bundle, Path("/opt/hyhal"), *image_dirs)]
    bind.append(f"{output.parent}:{output.parent}:rw")
    bind.extend(f"{host}:{guest}:ro" for host, guest in runtime["bind_ro"].items())
    if any("," in value for value in bind):
        raise ValueError("Unexpected comma in bind paths")
    command = ["python3","-B","-m","torch.distributed.run","--standalone","--nnodes=1",
               "--nproc-per-node=8", str(source), "fit",str(bundle),str(output),
               "--plan-sha",plan_sha,"--parent",parent]
    body = "set -e; source /opt/dtk/env.sh; exec " + shlex.join(
        ["env", *(f"{k}={v}" for k,v in env.items()), *command])
    apptainer = runtime["apptainer"]
    os.execv(apptainer,[apptainer,"exec","--rocm","--no-home","--bind",",".join(bind),
                       runtime["container"],"/bin/bash","-c",body])


def fit(bundle, plan_sha, output, parent):
    shared(bundle)
    shared(output.parent)
    if shutil.disk_usage(output.parent).free < 64_000_000_000:
        raise ValueError("The sharded checkpoint requires at least 64 GB free on shared storage")
    plan = validate_plan(bundle, plan_sha)
    job, step = os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURM_STEP_ID", "")
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if (job != parent or not step.isdecimal() or os.environ.get("SLURM_STEP_NUM_NODES") != "1" or
            int(os.environ["WORLD_SIZE"]) != WORLD or not 0 <= rank == local < WORLD):
        raise ValueError("Expected eight real ranks in one eligible Slurm node")

    import functools
    import importlib.metadata
    import torch
    import torch.distributed as dist
    from torch.distributed.checkpoint import FileSystemReader, save as save_distributed
    from torch.distributed.checkpoint.state_dict import get_state_dict
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
    from transformers.models.gemma3.modeling_gemma3 import Gemma3DecoderLayer
    from transformers.models.siglip.modeling_siglip import SiglipEncoderLayer

    if torch.cuda.device_count() != WORLD or not torch.version.hip:
        raise ValueError("Eight HIP DCU devices must be visible")
    device = torch.device("cuda", local)
    torch.cuda.set_device(local)
    torch.set_num_threads(1)
    dist.init_process_group("nccl")
    try:
        if rank == 0:
            output.mkdir(mode=0o700, exist_ok=False)
        dist.barrier()
        seed = 20261204
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        meta = bundle/"metadata"
        config = AutoConfig.from_pretrained(str(meta), local_files_only=True, trust_remote_code=False)
        if config.model_type != "gemma3" or config.architectures != ["Gemma3ForConditionalGeneration"]:
            raise ValueError("Expected the original full multimodal Gemma configuration")
        config.text_config.use_cache = False
        processor = AutoProcessor.from_pretrained(str(meta), local_files_only=True, trust_remote_code=False)
        images = [encode(processor, row, config, torch) for row in plan["samples"][rank::WORLD]]
        # Construct from metadata only. No model loader receives a checkpoint path.
        model = AutoModelForImageTextToText.from_config(config, trust_remote_code=False,
                                                       torch_dtype=torch.float32, attn_implementation="sdpa")
        model.config.use_cache = False
        # Transformers initializes this matrix to zero. A full scratch first update
        # needs a nonzero path from the language loss back to the vision encoder.
        torch.nn.init.normal_(model.model.multi_modal_projector.mm_input_projection_weight,
                              std=config.initializer_range)
        named = dict(model.named_parameters())
        sizes = {part: sum(value.numel() for name,value in named.items() if name.startswith(prefix))
                 for part,prefix in PARTS.items()}
        total = sum(p.numel() for p in named.values())
        if not 4_100_000_000 <= total <= 4_600_000_000 or not all(sizes.values()) or any(
                not p.requires_grad or p.dtype != torch.float32 for p in named.values()):
            raise ValueError("Original parameter volume and full trainable scope must be preserved")
        pick = {part: max((name for name in named if name.startswith(prefix)), key=lambda name:named[name].numel())
                for part,prefix in PARTS.items()}
        reference = {k: named[name].detach().reshape(-1)[:64].numpy().tobytes().hex() for k,name in pick.items()}
        cohort = [None] * WORLD
        dist.all_gather_object(cohort, reference)
        if any(item != reference for item in cohort):
            raise ValueError("Random initialization differs across data-parallel ranks")
        if rank == 0:
            write(output/"initialized.json", dict(constructor="AutoModelForImageTextToText.from_config",
                parameter_count=total, component_parameters=sizes, initial_sample_sha256=sha256(json_bytes(reference)).hexdigest(),
                seed=seed, witnesses=pick, step=f"{job}.{step}", transformers=importlib.metadata.version("transformers"),
                torch=torch.__version__, config_sha256=CONFIG_SHA, scope="all parameters",
                projector_initializer={"name":"normal","std":config.initializer_range}))
        model = FSDP(model, sharding_strategy=ShardingStrategy.FULL_SHARD, use_orig_params=True,
                     auto_wrap_policy=functools.partial(transformer_auto_wrap_policy,
                         transformer_layer_cls={Gemma3DecoderLayer, SiglipEncoderLayer}),
                     mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
                     device_id=device, sync_module_states=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, betas=(0.9,0.95), weight_decay=0.1)
        model.train()
        for update in range(1, STEPS+1):
            optimizer.zero_grad(set_to_none=True)
            start = (update-1)*ACCUMULATION
            micro_batches = images[start:start+ACCUMULATION]
            denominator = torch.tensor(sum(count for _,count in micro_batches), device=device)
            dist.all_reduce(denominator)
            params = {name: p for name,p in named.items() if name in pick.values()}
            before = witnesses(params, pick)
            metric = torch.zeros((), device=device)
            for batch,count in micro_batches:
                data = {name:value.to(device) for name,value in batch.items()}
                loss = model(**data, use_cache=False).loss.float()
                local_loss = loss * count
                (local_loss * (WORLD / denominator)).backward()
                metric += local_loss.detach()
            dist.all_reduce(metric)
            result_loss = (metric / denominator).item()
            gradient = model.clip_grad_norm_(1).item()
            if not isfinite(result_loss) or not isfinite(gradient) or gradient <= 0:
                raise ValueError("A full optimizer update requires finite real multimodal gradients")
            optimizer.step()
            after = witnesses(params, pick)
            changes = torch.tensor([int(not torch.equal(before[k], after[k])) for k in PARTS], device=device)
            dist.all_reduce(changes)
            if not bool(torch.all(changes > 0).item()):
                raise ValueError("Missing parameter delta in text, vision, or projector witness")
            if rank == 0:
                with (output/"loss.jsonl").open("ab") as log:
                    log.write(json_bytes(dict(global_step=update,loss=result_loss,grad_norm=gradient,
                        supervised_tokens=int(denominator.item()), optimizer_updates=update,
                        local_shards_changed=dict(zip(PARTS,changes.tolist())))))
        model_state, optim_state = get_state_dict(model, optimizer)
        save_distributed({"model":model_state,"optimizer":optim_state},checkpoint_id=output/"checkpoint-2")
        torch.save({"cpu":torch.get_rng_state(),"hip":torch.cuda.get_rng_state(),"global_step":STEPS},
                   output/f"rng-{rank:03d}.pt")
        peak = torch.tensor(torch.cuda.max_memory_reserved(), device=device)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        dist.barrier()
        if rank == 0:
            checkpoint_meta = FileSystemReader(output/"checkpoint-2").read_metadata()
            keys = checkpoint_meta.state_dict_metadata
            if (not any(name.startswith("model.") for name in keys) or
                    not any(name.startswith("optimizer.") for name in keys) or
                    sum((output/f"rng-{index:03d}.pt").is_file() for index in range(WORLD)) != WORLD):
                raise ValueError("Missing model, optimizer, or per-rank RNG checkpoint state")
            write(output/"result.json", dict(step=f"{job}.{step}",world=WORLD,optimizer_updates=STEPS,
                  parameter_count=total,gradient_accumulation=ACCUMULATION, checkpoint="checkpoint-2",
                  consumed_training_images=WORLD*STEPS*ACCUMULATION, input_sha256=plan_sha,
                  model_checkpoint_weights_loaded=0, peak_reserved_bytes_max_rank=peak.item()))
    finally:
        dist.destroy_process_group()


def main():
    parser = ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    make = phases.add_parser("prepare")
    for key in ("project", "original", "binding", "data", "output"):
        make.add_argument(key, type=Path)
    make.add_argument("--binding-sha", required=True)
    make.add_argument("--data-sha", required=True)
    for phase in ("worker","fit"):
        train = phases.add_parser(phase)
        train.add_argument("bundle", type=Path)
        train.add_argument("output", type=Path)
        train.add_argument("--plan-sha", required=True)
        train.add_argument("--parent", required=True)
        if phase == "worker":
            train.add_argument("--runtime", required=True, type=Path)
            train.add_argument("--node", required=True)
    args = parser.parse_args()
    if args.phase == "prepare":
        print(json.dumps(dict(canary_sha256=prepare(args.project, args.original, args.binding, args.binding_sha,
                                                 args.data, args.data_sha, args.output)),sort_keys=True))
    elif args.phase == "worker":
        worker(args.runtime,args.bundle,args.plan_sha,args.output,args.parent,args.node)
    else:
        fit(args.bundle,args.plan_sha,args.output,args.parent)


if __name__ == "__main__":
    main()
