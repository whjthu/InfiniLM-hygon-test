"""Train the original DiffSynth Z-Image module with pinned data and resumable DDP."""

from argparse import ArgumentParser
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import runpy
import sys
from time import monotonic

from data import digest, identity, write
from zimage_native_data import ExposureSchedule, TrainingView


def pinned_json(file, expected):
    if digest(file) != expected:
        raise ValueError(f"Frozen identity changed for {file.name}")
    return json.loads(file.read_bytes())


def stage_identity(metadata, expected_run, scheduler):
    cursor = scheduler.restore_cursor(metadata["cursor"])
    if metadata["identity"] != expected_run or metadata["step"] != cursor:
        raise ValueError("Checkpoint does not match this full training recipe")
    return cursor


def find_epoch_files(checkpoint, world):
    files = {file.name for file in checkpoint.iterdir() if file.is_file()}
    expected = {"adapter-state.safetensors", "lora.safetensors", "optimizer.bin", "scheduler.bin"}
    expected.update(f"random_states_{rank}.pkl" for rank in range(world))
    if files - {"complete.json"} != expected:
        raise ValueError("Incomplete Accelerate checkpoint or unexpected full-base weights")
    return {name: digest(checkpoint / name) for name in sorted(expected)}


def configure_runtime_cache():
    provided = os.environ.get("ZIMAGE_RUN_CACHE")
    rank = os.environ.get("RANK", "")
    if not provided or not rank.isdecimal():
        raise ValueError("Expected an owned per-rank cache directory")
    parent = Path(provided).resolve(strict=True)
    cache = parent / f"rank-{int(rank):03d}"
    cache.mkdir(mode=0o700)
    for name, directory in (
        ("HOME","home"),("XDG_CONFIG_HOME","config"),("XDG_CACHE_HOME","cache"),
        ("HF_HOME","hf"),("TMPDIR","tmp"),("MIOPEN_USER_DB_PATH","miopen-db"),
        ("MIOPEN_CUSTOM_CACHE_DIR","miopen-kernels"),
    ):
        path = cache / directory
        path.mkdir(mode=0o700)
        os.environ[name] = str(path)


def configure_checkpointing(accelerator, trainable, torch):
    from safetensors.torch import load_file, save_file

    def save(models, weights, directory):
        if len(models) != 1 or len(weights) != 1:
            raise ValueError("Expected exactly one replicated native model")
        weights.clear()
        if accelerator.is_main_process:
            values = {name: p.detach().cpu().contiguous() for name,p in trainable.items()}
            if not all(key.startswith("pipe.dit.") for key in values):
                raise ValueError("The adapter escaped the original trainable transformer")
            save_file(values, str(Path(directory) / "adapter-state.safetensors"))
            export = {key.removeprefix("pipe.dit."): value for key,value in values.items()}
            save_file(export, str(Path(directory) / "lora.safetensors"))

    def load(models, directory):
        if len(models) != 1:
            raise ValueError("Expected exactly one native model to restore")
        models.clear()
        restored = load_file(str(Path(directory) / "adapter-state.safetensors"), device="cpu")
        if restored.keys() != trainable.keys():
            raise ValueError("The saved adapter tensor names differ")
        with torch.no_grad():
            for name, value in restored.items():
                parameter = trainable[name]
                if parameter.shape != value.shape or parameter.dtype != value.dtype:
                    raise ValueError(f"Saved shape or precision differs for {name}")
                parameter.copy_(value)

    accelerator.register_save_state_pre_hook(save)
    accelerator.register_load_state_pre_hook(load)


def adapter_fingerprint(accelerator, params, torch):
    witness = sha256()
    for name, value in sorted(params.items()):
        raw = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        witness.update(name.encode())
        witness.update(raw)
    local = torch.tensor(list(witness.digest()), dtype=torch.int32, device=accelerator.device)
    replicas = accelerator.gather(local).reshape(accelerator.num_processes,-1)
    if not bool((replicas == replicas[0]).all()):
        raise ValueError("Ranks disagree on their adapter values")
    return witness.hexdigest()


def checkpoint(accelerator, output, step, identity_hash, schedule, adapter):
    target = output / f"checkpoint-{step:06d}"
    stage = target.with_name(f".{target.name}.incomplete")
    if accelerator.is_main_process:
        if target.exists():
            raise FileExistsError(target)
        stage.mkdir(mode=0o700)
    accelerator.wait_for_everyone()
    accelerator.save_state(str(stage))
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        members = find_epoch_files(stage, accelerator.num_processes)
        write(stage / "complete.json", {"identity": identity_hash, "step": step, "adapter_hash": adapter,
                                        "members": members, "cursor": schedule.checkpoint_cursor(step)})
        stage.rename(target)
    accelerator.wait_for_everyone()


def use_original_module(cfg, accelerator):
    native_source = Path(cfg["native_source"])
    entry = native_source / "examples/z_image/model_training/train.py"
    if digest(entry) != cfg["native_train_sha256"]:
        raise ValueError("Not the frozen original DiffSynth training entry")
    manifest = pinned_json(Path(cfg["weights_manifest"]),cfg["weights_manifest_sha256"])
    by_id = {row["asset_id"]: row for row in manifest["independent_runtime"]["files"]}
    runtime = Path(cfg["weights"])

    def asset(number):
        record = by_id[number]
        path = runtime / record["path"]
        if path.stat().st_size != record["bytes"]:
            raise ValueError(f"Sealed publisher asset {number} has changed size")
        return str(path)

    paths = [[asset(i) for i in (14,15,16)], [asset(i) for i in (5,6,7)], asset(19)]
    preset = asset(20)
    if digest(Path(preset)) != by_id[20]["SHA256"]:
        raise ValueError("The original preset adapter differs")
    sys.path.insert(0,str(native_source))
    native = runpy.run_path(str(entry))
    options = dict(model_paths=json.dumps(paths), tokenizer_path=str(runtime/"base/tokenizer"),
                   lora_base_model="dit", lora_target_modules="to_q,to_k,to_v,to_out.0,w1,w2,w3",
                   lora_rank=4, preset_lora_path=preset,preset_lora_model="dit",
                   use_gradient_checkpointing=True,device=str(accelerator.device),task="sft")
    return native["ZImageTrainingModule"](**options)


def train(cfg, output, checkpoint_source=None, checkpoint_sha=None, stop_after=None):
    configure_runtime_cache()
    import accelerate
    import numpy
    import torch
    from accelerate import Accelerator, DistributedDataParallelKwargs

    if (os.environ.get("SLURM_JOB_ID") != cfg["slurm_parent"]
            or not os.environ.get("SLURM_STEP_ID","").isdecimal() or not torch.version.hip):
        raise ValueError("The run requires an admitted HIP Slurm job")
    provider = Path(accelerate.__file__).resolve().parent
    manifest = cfg["accelerate_checkpoint_abi"]
    if (accelerate.__version__ != manifest["version"]
            or any(digest(provider / name) != pin for name,pin in manifest["sha256"].items())):
        raise ValueError("The installed Accelerate checkpoint provider differs")
    rank_group = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=1,
                             kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False)])
    if rank_group.num_processes != cfg["world"] or rank_group.device.type != "cuda":
        raise ValueError("Actual device topology differs from the admitted recipe")
    if torch.cuda.mem_get_info(rank_group.device)[0] < cfg["min_free_bytes_before_load"]:
        raise ValueError("Not enough device memory to start the full native model")
    raw_data = TrainingView(Path(cfg["csv_release"]), cfg["csv_release_sha"])
    schedule = ExposureSchedule(count=len(raw_data.samples),world=cfg["world"],accumulation=cfg["accumulation"],
                                seed=cfg["seed"],receipt_sha=raw_data.identity,
                                dataset_identity=identity([r["id"] for r in raw_data.samples]))
    seed = cfg["seed"]
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    native = use_original_module(cfg,rank_group)
    native.train()
    native.pipe.scheduler.set_timesteps(1000,training=True)
    trainable = {name: p for name,p in native.named_parameters() if p.requires_grad}
    if (len(trainable),sum(p.numel() for p in trainable.values())) != (476, 9922560):
        raise ValueError("Unexpected native trainable tensor boundary")
    adam = torch.optim.AdamW(trainable.values(),lr=cfg["learning_rate"],weight_decay=0.01)
    learning = torch.optim.lr_scheduler.ConstantLR(adam,factor=1.0,total_iters=0)
    model, optimizer, lr = rank_group.prepare(native,adam,learning)
    frozen = [(p,p._version) for p in native.parameters() if not p.requires_grad]
    rank_seed = seed + rank_group.process_index + 1
    random.seed(rank_seed)
    numpy.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    data = raw_data.open_native(cfg["height"],cfg["width"])
    if len(data) != len(raw_data.samples):
        raise ValueError("Unexpected native dataset size")
    configure_checkpointing(rank_group,trainable,torch)
    start = 0
    training_identity = identity({key: value for key,value in cfg.items() if key != "slurm_parent"})
    before = adapter_fingerprint(rank_group,trainable,torch)
    if checkpoint_source is not None:
        if not checkpoint_sha:
            raise ValueError("A resumed run requires the immutable previous checkpoint identity")
        saved = pinned_json(checkpoint_source / "complete.json",checkpoint_sha)
        start = stage_identity(saved,training_identity,schedule)
        if find_epoch_files(checkpoint_source,cfg["world"]) != saved["members"]:
            raise ValueError("A saved checkpoint member differs")
        rank_group.load_state(str(checkpoint_source))
        before = adapter_fingerprint(rank_group,trainable,torch)
        if before != saved["adapter_hash"]:
            raise ValueError("Restored adapter differs across ranks or from the checkpoint")
    final = cfg["updates"] if stop_after is None else stop_after
    if not 0 <= start < final <= cfg["updates"]:
        raise ValueError("No remaining optimizer updates inside the frozen training budget")
    if rank_group.is_main_process:
        output.mkdir(mode=0o700)
        write(output/"training-entry.json",{"identity":training_identity,"start":start,"world":cfg["world"],
                                             "effective_batch":schedule.batch,"sample_count":len(raw_data.samples)})
    rank_group.wait_for_everyone()
    mark = monotonic()
    previous_adapter = before
    for update in range(start,final):
        optimizer.zero_grad(set_to_none=True)
        values = []
        current = schedule.shard(update,rank_group.process_index)
        for index, ordinal in enumerate(current):
            sample,_ = raw_data.sample(data,ordinal,cfg["height"],cfg["width"])
            avoid_sync = index < len(current)-1
            with rank_group.no_sync(model) if avoid_sync else nullcontext():
                loss = model(sample)
                if not bool(torch.isfinite(loss)):
                    raise ValueError("Nonfinite native flow-matching loss")
                rank_group.backward(loss / schedule.accumulation)
                values.append(loss.detach().float())
        if any(p.grad is None for p in trainable.values()):
            raise ValueError("At least one declared LoRA tensor has no gradient")
        norm = rank_group.clip_grad_norm_(trainable.values(),1.0)
        if not bool(torch.isfinite(norm)) or norm.item() <= 0:
            raise ValueError("The true unscaled optimizer update has an invalid gradient norm")
        optimizer.step()
        if rank_group.optimizer_step_was_skipped:
            raise ValueError("A skipped optimizer step cannot count toward the released dose")
        lr.step()
        step = update + 1
        summed = rank_group.gather(torch.stack(values).mean().reshape(1)).mean()
        if rank_group.is_main_process:
            with (output/"loss.jsonl").open("a",encoding="utf-8",newline="\n") as stream:
                stream.write(json.dumps({"global_step":step,"loss":summed.item(),"grad_norm":norm.item(),
                                         "lr":lr.get_last_lr()[0],"cumulative_exposures":step*schedule.batch})+"\n")
        saved_now = step % cfg["checkpoint_every"]==0 or step==final
        if step==start+1 or saved_now:
            if any(p.grad is not None or p._version != version for p,version in frozen):
                raise ValueError("Frozen model parameters received gradients or changed in-place")
            adapter = adapter_fingerprint(rank_group,trainable,torch)
            if adapter == previous_adapter:
                raise ValueError("The declared model update left the adapter unchanged")
            previous_adapter = adapter
            if saved_now:
                checkpoint(rank_group,output,step,training_identity,schedule,adapter)
    rank_group.wait_for_everyone()
    if rank_group.is_main_process:
        write(output/"training-result.json",{"schema":1,"original_parent":cfg["slurm_parent"],
              "slurm_step":os.environ.get("SLURM_STEP_ID"),"updates":final-start,"start":start,"last_step":final,
              "target_updates":cfg["updates"],"effective_batch":schedule.batch,"identity":training_identity,
              "initial_adapter_hash":before,"final_adapter_hash":previous_adapter,
              "elapsed_seconds":monotonic()-mark})


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("recipe",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--recipe-sha",required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--checkpoint-sha")
    p.add_argument("--stop-after",type=int)
    a = p.parse_args()
    cfg = pinned_json(a.recipe,a.recipe_sha)
    if any(type(cfg[name]) is not int or cfg[name] <= 0 for name in
           ("world","height","width","accumulation","updates","checkpoint_every")):
        raise ValueError("Invalid positive training recipe fields")
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from training_pipeline_contracts import need_shared_storage
    need_shared_storage(a.output.parent.resolve(strict=True))
    train(cfg,a.output,a.checkpoint,a.checkpoint_sha,a.stop_after)


if __name__ == "__main__":
    main()
