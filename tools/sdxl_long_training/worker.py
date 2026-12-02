"""Native SDXL UNet Attention LoRA under torchrun and Slurm."""

from argparse import ArgumentParser
from contextlib import nullcontext
import ctypes
import io
import json
import math
import os
from pathlib import Path
import random
import re
import socket
from time import monotonic

from checkpoint import restore, save, verify
from data import Batches, digest, identity, sample_seeds, write


def pixels(root, sample, resolution, torch):
    from hashlib import sha256
    import numpy as np
    from PIL import Image

    path = (root / sample["file"]).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Sample escapes source data root")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != sample["sha256"]:
        raise ValueError("Sample bytes differ after admission")
    with Image.open(io.BytesIO(raw)) as original:
        image = original.convert("RGB")
        w, h = image.size
        width, height = (resolution, h * resolution // w) if w < h else (w * resolution // h, resolution)
        image = image.resize((width, height), Image.Resampling.BILINEAR)
        top, left = int(round((height - resolution) / 2)), int(round((width - resolution) / 2))
        image = image.crop((left, top, left + resolution, top + resolution))
        rgb = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).unsqueeze(0)
    return rgb.float().div_(127.5).sub_(1), [h, w, top, left, resolution, resolution]


def device_pci(local):
    lib = ctypes.CDLL("libamdhip64.so")
    output = ctypes.create_string_buffer(32)
    if lib.hipDeviceGetPCIBusId(output, len(output), local):
        raise RuntimeError("Cannot identify actual HIP PCI bus")
    value = output.value.decode("ascii").lower()
    if re.fullmatch(r"[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", value):
        value = "0000:" + value
    if not re.fullmatch(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", value):
        raise ValueError("Invalid HIP PCI bus address")
    return value


def check_ranks(roster, nodes, world):
    fields = {(item["node"], item["local"]) for item in roster}
    if ([item["rank"] for item in roster] != list(range(world))
            or fields != {(node, local) for node in nodes for local in range(8)}
            or len({(item["node"], item["pci"]) for item in roster}) != world):
        raise ValueError("DDP rank topology or actual device placement changed")


def build(config, device, torch):
    from diffusers import DDPMScheduler, StableDiffusionXLPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import save_file

    pipeline = StableDiffusionXLPipeline.from_pretrained(
        config["weights"], local_files_only=True, torch_dtype=torch.bfloat16, use_safetensors=True)
    schedule = DDPMScheduler.from_pretrained(config["weights"], subfolder="scheduler", local_files_only=True)
    pipeline.to(device)
    pipeline.vae.to(dtype=torch.float32).requires_grad_(False).eval()
    for encoder in (pipeline.text_encoder, pipeline.text_encoder_2):
        encoder.requires_grad_(False).eval()
    unet = pipeline.unet
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=4, lora_alpha=4, init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    trainable = [(key, parameter) for key, parameter in unet.named_parameters() if parameter.requires_grad]
    if len(trainable) != 1120 or any(".lora_" not in key for key, _ in trainable):
        raise ValueError("Expected the original SDXL 1,120 Attention LoRA tensors")
    # Maintain the production adapter's master weights in float32.
    for _, parameter in trainable:
        parameter.data = parameter.data.float()
    unet.train()

    def export(model, path):
        state = {key: tensor.detach().cpu().contiguous() for key, tensor in get_peft_model_state_dict(model).items()}
        if not state or any(not torch.isfinite(value).all() for value in state.values()):
            raise ValueError("Adapter state is empty or nonfinite")
        save_file(state, str(path / "adapter.safetensors"))
        StableDiffusionXLPipeline.save_lora_weights(
            path, unet_lora_layers=convert_state_dict_to_diffusers(state), safe_serialization=True)

    def set_adapter(model, state):
        known = get_peft_model_state_dict(model)
        if known.keys() != state.keys() or any(known[k].shape != state[k].shape for k in state):
            raise ValueError("Restore adapter names or shapes differ")
        set_peft_model_state_dict(model, state)
        if any(not torch.equal(v.detach().cpu(), state[k]) for k, v in get_peft_model_state_dict(model).items()):
            raise ValueError("Restore adapter values differ after loading")

    return pipeline, schedule, trainable, export, set_adapter


def rng(torch, seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def foreground_weights(root, sample, times, shape, factor, device, torch):
    from hashlib import sha256
    import numpy as np
    from PIL import Image

    path = (root / sample["mask"]).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Foreground mask escapes source data root")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != sample["mask_sha256"]:
        raise ValueError("Foreground mask changed after admission")
    h, w, top, left, target_h, target_w = times
    width, height = (target_w, h * target_h // w) if w < h else (w * target_w // h, target_h)
    with Image.open(io.BytesIO(raw), formats=("PNG",)) as original:
        if original.size != (w, h):
            raise ValueError("Foreground mask does not match the actual training image geometry")
        mask = original.convert("L").resize((width, height), Image.Resampling.NEAREST)
        mask = mask.crop((left, top, left + target_w, top + target_h))
        values = torch.from_numpy(np.array(mask, copy=True)).float().reshape(1, 1, target_h, target_w).div_(255)
    occupancy = torch.nn.functional.interpolate(values, size=shape, mode="area")
    weights = 1 + (factor - 1) * occupancy
    return (weights / weights.mean()).to(device)


def forward(config, sample, seeds, model, pipeline, scheduler, root, device, torch, *, training=False):
    image, times = pixels(root, sample, config["resolution"], torch)
    zseed, nseed, tseed = seeds
    with torch.no_grad():
        embeds, _, pooled, _ = pipeline.encode_prompt(prompt=sample["caption"], device=device, do_classifier_free_guidance=False)
        distribution = pipeline.vae.encode(image.to(device)).latent_dist
        latent_noise = torch.randn(distribution.mean.shape, generator=rng(torch, zseed), dtype=torch.float32).to(device)
        latent = (distribution.mean + distribution.std * latent_noise) * pipeline.vae.config.scaling_factor
        latent = latent.to(dtype=torch.bfloat16)
        noise = torch.randn(latent.shape, generator=rng(torch, nseed), dtype=torch.float32).to(device, torch.bfloat16)
        t = torch.randint(scheduler.config.num_train_timesteps, (1,), generator=rng(torch, tseed)).to(device)
        noisy = scheduler.add_noise(latent, noise, t)
        prediction_type = scheduler.config.prediction_type
        if prediction_type not in {"epsilon", "v_prediction"}:
            raise ValueError("Unsupported original scheduler prediction type")
        target = noise if prediction_type == "epsilon" else scheduler.get_velocity(latent, noise, t)
        condition = {"text_embeds": pooled, "time_ids": torch.tensor([times], device=device, dtype=pooled.dtype)}
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        value = model(noisy, t, embeds, added_cond_kwargs=condition, return_dict=False)[0]
    if training and config.get("objective") == "foreground-weighted-mse":
        weights = foreground_weights(root, sample, times, value.shape[-2:], config["foreground_weight"], device, torch)
        return ((value.float() - target.float()).square() * weights).mean()
    return torch.nn.functional.mse_loss(value.float(), target.float(), reduction="mean")


def adapter_identity(trainable, torch):
    from hashlib import sha256

    h = sha256()
    for name, tensor in sorted(trainable):
        h.update(name.encode("utf-8") + b"\0")
        h.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def same_signature(value, world, dist):
    submitted = [None] * world
    dist.all_gather_object(submitted, value)
    if len(set(submitted)) != 1:
        raise ValueError("DDP replicas no longer agree on adapter identity")


def dev_loss(config, admitted, root, pipeline, noises, device, rank, world, torch, dist):
    dev = sorted(admitted["dev"], key=lambda row: identity([config["seed"], "dev", row["id"]]))[:128]
    if not dev:
        return None
    result = torch.zeros((), dtype=torch.float32, device=device)
    pipeline.unet.eval()
    try:
        with torch.no_grad():
            for slot in range(rank, len(dev), world):
                result += forward(config, dev[slot], sample_seeds(config["seed"], -1, slot),
                                  pipeline.unet, pipeline, noises, root, device, torch)
        dist.all_reduce(result)
    finally:
        pipeline.unet.train()
    value = float(result.item()) / len(dev)
    if not math.isfinite(value):
        raise ValueError("Nonfinite frozen development loss")
    return dict(eval_loss=value, eval_samples=len(dev), eval_plan_sha256=identity([row["id"] for row in dev]))


def append_metric(path, data):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(data, allow_nan=False) + "\n")


def fit(config, out):
    import torch
    import torch.distributed as dist

    if not os.environ.get("SLURM_STEP_ID", "").isdecimal() or torch.version.hip is None:
        raise ValueError("Expected an owned numbered Slurm job and real ROCm device")
    rank, world, local = (int(os.environ[key]) for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    if world != 8 * len(config["nodes"]) or torch.cuda.device_count() != 8 or not 0 <= local < 8:
        raise ValueError("Torchrun world differs from frozen Slurm allocation")
    torch.cuda.set_device(local)
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    device = torch.device("cuda", local)
    dist.init_process_group(backend="nccl")
    try:
        observed = [None] * world
        dist.all_gather_object(observed, dict(rank=rank, node=socket.gethostname().split(".")[0],
                                             local=local, pci=device_pci(local)))
        check_ranks(observed, config["nodes"], world)
        if rank == 0:
            write(out / "rank-topology.json", observed)
        execute(config, out, rank, world, local, device, torch, dist)
    finally:
        dist.destroy_process_group()


def execute(config, out, rank, world, local, device, torch, dist):
    data_path = Path(config["admitted"])
    if digest(data_path) != config["admitted_sha"]:
        raise ValueError("Immutable data receipt differs")
    admitted = json.loads(data_path.read_bytes())
    root = Path(admitted["data_root"]).resolve(strict=True)
    training = admitted["train"]
    batches = Batches(len(training), config["batch"], config["seed"])
    if admitted["scope"] != config["scope"]:
        raise ValueError("Train scope differs from input materialization")
    objective = config.get("objective", "native-mse")
    signature = identity({key: config[key] for key in ("admitted_sha", "weights_manifest_sha", "steps", "seed", "resolution",
                                                        "batch", "save_steps", "learning_rate", "scope", "code_sha256")}
                         | {"world": world, "objective": objective, "foreground_weight": config.get("foreground_weight")})
    pipeline, noises, trainable, export, set_adapter = build(config, device, torch)
    from torch.nn.parallel import DistributedDataParallel

    model = DistributedDataParallel(pipeline.unet, device_ids=[local], output_device=local, broadcast_buffers=False)
    params = [p for _, p in trainable]
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"], betas=(0.9, 0.999), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=0)
    start = 0
    if config.get("resume"):
        origin = Path(config["resume"])
        manifests = [verify(origin, signature) if rank == 0 else None]
        dist.broadcast_object_list(manifests, src=0)
        doc = restore(origin, manifests[0], rank, torch, optimizer, scheduler, pipeline.unet, set_adapter)
        start = doc["step"]
        previous = identity([training[index]["id"] for index in batches.global_batch(start - 1)])
        if start >= config["stop_after"] or doc["last_batch_sha256"] != previous:
            raise ValueError("Resume cursor or preceding real data batch differs")
    initial = adapter_identity(trainable, torch)
    same_signature(initial, world, dist)
    if config.get("reference_initial_adapter") and initial != config["reference_initial_adapter"]:
        raise ValueError("Actual initial adapter differs from the paired reference")
    if rank == 0:
        write(out / "training-parameters.json", [{"name": name, "shape": list(tensor.shape),
                                                 "elements": tensor.numel(), "dtype": str(tensor.dtype)}
                                                for name, tensor in trainable])
    initial_dev = dev_loss(config, admitted, root, pipeline, noises, device, rank, world, torch, dist)
    if rank == 0 and initial_dev:
        append_metric(out / "loss.jsonl", {"global_step": start, **initial_dev})
    latest = None
    for step in range(start, config["stop_after"]):
        begin = monotonic()
        local_examples = batches.local_samples(step, rank, world)
        optimizer.zero_grad(set_to_none=True)
        accumulated = torch.zeros((), dtype=torch.float32, device=device)
        for index, (slot, sample) in enumerate(local_examples):
            context = model.no_sync() if index + 1 < len(local_examples) else nullcontext()
            with context:
                loss = forward(config, training[sample], sample_seeds(config["seed"], step, slot),
                               model, pipeline, noises, root, device, torch, training=True)
                (loss / len(local_examples)).backward()
                accumulated += loss.detach()
        dist.all_reduce(accumulated)
        value = float(accumulated.item()) / config["batch"]
        if not math.isfinite(value) or any(p.grad is None for p in params):
            raise ValueError("Nonfinite loss or missing trainable gradient")
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        current = step + 1
        if int(optimizer.state[params[0]]["step"].item()) != current:
            raise ValueError("Native AdamW step counter differs")
        input_sha = identity([training[index]["id"] for index in batches.global_batch(step)])
        peak = torch.tensor([monotonic()-begin, torch.cuda.max_memory_reserved() / 2**20],
                            dtype=torch.float32, device=device)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        if rank == 0:
            wall, hbm = peak.tolist()
            append_metric(out / "loss.jsonl", dict(global_step=current, optimizer_updates=current, loss=value, lr=lr,
                                                   grad_norm=grad, batch_sha256=input_sha, samples_seen=current * config["batch"],
                                                   world=world, training_objective=objective, step_wall_s=wall, peak_hbm_mib=hbm,
                                                   step_time_excludes_checkpoint=True))
        if current % config["save_steps"] == 0 or current == config["stop_after"]:
            state = adapter_identity(trainable, torch)
            same_signature(state, world, dist)
            latest = save(out, current, rank, world, signature, input_sha, torch, dist, optimizer, scheduler,
                          pipeline.unet, export)
            evaluation = dev_loss(config, admitted, root, pipeline, noises, device, rank, world, torch, dist)
            if rank == 0 and evaluation:
                append_metric(out / "loss.jsonl", {"global_step": current, **evaluation})
    if rank == 0:
        final = adapter_identity(trainable, torch)
        if not latest or final == initial:
            raise ValueError("No real SDXL LoRA checkpoint or trainable change")
        verify(latest, signature)
        write(out / "worker-result.json", dict(schema=1, first_step=start, final_step=config["stop_after"],
                                                actual_optimizer_updates=config["stop_after"]-start, world=world,
                                                target_steps=config["steps"], checkpoint=str(latest), signature=signature,
                                                initial_adapter_sha256=initial, final_adapter_sha256=final, training_objective=objective,
                                                step=os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.configuration.read_bytes())
    for name, sha in config["code_sha256"].items():
        if digest(Path(__file__).with_name(name)) != sha:
            raise ValueError("SDXL worker source changed")
    fit(config, args.output.resolve(strict=True))


if __name__ == "__main__":
    main()
