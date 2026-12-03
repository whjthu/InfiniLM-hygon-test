"""Qualify two global-batch-16 Whisper updates and an eight-DCU checkpoint restart."""

from argparse import ArgumentParser
from contextlib import nullcontext
import ctypes
from datetime import timedelta
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
import socket
import subprocess
import sys

from audio_release_preflight import checksum, digest, pinned
from whisper_audio_resume16 import sample_order
from whisper_audio_update import encode, parameters_sha, write


WORLD = 8
ACCUMULATION = 2
GLOBAL_BATCH = WORLD * ACCUMULATION
UPDATES = 2


def at(path):
    return json.loads(path.read_bytes())


def training_plan(project, spec):
    return sample_order(project, {**spec, "updates": UPDATES * GLOBAL_BATCH})


def occurrence(step, microstep, rank):
    if not 0 <= step < UPDATES or not 0 <= microstep < ACCUMULATION or not 0 <= rank < WORLD:
        raise ValueError("Unexpected optimizer, microstep or rank cursor")
    return (step * ACCUMULATION + microstep) * WORLD + rank


def verify_model_files(spec):
    root = Path(spec["model_root"]).resolve(strict=True)
    for name, binding in spec["model_assets"].items():
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("Whisper checkpoint members must be filenames")
        file = root / name
        if file.stat().st_size != binding["bytes"]:
            raise ValueError("Whisper checkpoint member size differs")
        pinned(file, binding["sha256"])
    return root


def encode_pinned(project, processor, item, sample):
    features, labels, evidence = encode(project, processor, item, sample, item["frames"])
    if tuple(features.shape) != (1, 128, 3000) or item["frames"] > 480000:
        raise ValueError("Unexpected Whisper feature geometry or truncated waveform")
    tokenizer = processor.tokenizer
    sequence = labels[0].tolist()
    specials = set(tokenizer.all_special_ids)
    lexical = sum(token not in specials for token in sequence)
    if len(sequence) < 3 or lexical == 0:
        raise ValueError("Expected a nonempty transcript")
    return features, labels, {**evidence, "lexical_tokens": lexical, "supervised_tokens": len(sequence) - 1}


def freeze(project, spec, plan_sha):
    from transformers import WhisperProcessor

    processor = WhisperProcessor.from_pretrained(verify_model_files(spec), local_files_only=True)
    order, samples = training_plan(project, spec)
    inputs = []
    for index, (item, sample) in enumerate(samples):
        _, _, evidence = encode_pinned(project, processor, item, sample)
        inputs.append({"index": index, **evidence})
    return {"schema": 1, "plan_sha256": plan_sha, "order_sha256": order,
            "layout": [UPDATES, ACCUMULATION, WORLD], "inputs": inputs}


def validate_lock(lock, plan_sha):
    if (lock["schema"] != 1 or lock["plan_sha256"] != plan_sha or
            lock["layout"] != [UPDATES, ACCUMULATION, WORLD] or len(lock["inputs"]) != UPDATES * GLOBAL_BATCH):
        raise ValueError("Dosage lock belongs to a different plan or geometry")
    ids, pcm = set(), set()
    for i, row in enumerate(lock["inputs"]):
        if (row["index"] != i or row["sample_rate"] != 16000 or
                not 0 < row["frames"] <= 480000 or not 0 < row["lexical_tokens"] <= row["supervised_tokens"]):
            raise ValueError("Invalid occurrence index or effective training dose")
        ids.add(digest(row["sample_id_sha256"]))
        pcm.add(digest(row["pcm_sha256"]))
        digest(row["labels_sha256"])
        digest(row["features_sha256"])
    if len(ids) != len(lock["inputs"]) or len(pcm) != len(lock["inputs"]):
        raise ValueError("Dosage lock contains repeated utterances or audio")


def gpu_ids(value):
    ids = []
    for item in value.split(","):
        if not re.fullmatch(r"[0-9]{1,4}(?:-[0-9]{1,4})?", item):
            raise ValueError("Slurm STEP_GPUS must identify the claimed cards")
        a, _, z = item.partition("-")
        lo, hi = int(a), int(z or a)
        if not 0 <= hi - lo < WORLD:
            raise ValueError("Invalid Slurm GPU index span")
        ids.extend(range(lo, hi + 1))
    if len(ids) != WORLD or len(set(ids)) != WORLD:
        raise ValueError("Exactly eight distinct Slurm GPU indices are required")
    return ids


def step_identity(spec):
    parent, number = (os.environ[name] for name in ("SLURM_JOB_ID", "SLURM_STEP_ID"))
    if parent != spec["parent"] or not number.isdecimal() or os.environ["SLURM_NTASKS"] != "1":
        raise ValueError("Expected the isolated one-task numbered Slurm step")
    return f"{parent}.{number}", gpu_ids(os.environ["SLURM_STEP_GPUS"])


def device_identity(torch, rank, expected_node):
    if torch.cuda.device_count() != WORLD or int(os.environ["LOCAL_RANK"]) != rank:
        raise ValueError("Each of eight same-node ranks must see the claimed full DCU set")
    torch.cuda.set_device(rank)
    name = socket.gethostname().split(".", 1)[0]
    if name != expected_node:
        raise ValueError("Device worker started on a different node")
    hip = ctypes.CDLL("libamdhip64.so")
    pci = ctypes.create_string_buffer(32)
    if hip.hipDeviceGetPCIBusId(pci, len(pci), rank) != 0:
        raise ValueError("HIP PCI device query failed")
    board = pci.value.decode("ascii").lower()
    if not re.fullmatch(r"(?:[0-9a-f]{4,8}:)?[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", board):
        raise ValueError("Unexpected HIP PCI identity")
    return {"rank": rank, "device": rank, "node": name, "pci": board}


def gather(dist, payload):
    result = [None] * WORLD
    dist.all_gather_object(result, payload)
    return result


def load_model(spec, root, adapter_path):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(root, local_files_only=True)
    base = WhisperForConditionalGeneration.from_pretrained(root, local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    if adapter_path is None:
        wrapped = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                 target_modules=["q_proj", "v_proj"], bias="none"))
    else:
        wrapped = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
    wrapped.eval()
    adapter = [(k, v) for k, v in wrapped.named_parameters() if v.requires_grad]
    frozen = [(k, v) for k, v in wrapped.named_parameters() if not v.requires_grad]
    if len(adapter) != 160 or any("lora_" not in name for name, _ in adapter):
        raise ValueError("Expected the 160 qualified trainable Whisper LoRA tensors")
    ddp = torch.nn.parallel.DistributedDataParallel(wrapped, device_ids=[torch.cuda.current_device()],
                                                    broadcast_buffers=False)
    return processor, wrapped, ddp, adapter, frozen


def dose(lock, index):
    items = lock["inputs"][index * GLOBAL_BATCH:(index + 1) * GLOBAL_BATCH]
    return {key: sum(item[key] for item in items) for key in ("frames", "lexical_tokens", "supervised_tokens")}


def update(torch, dist, project, processor, wrapped, ddp, optimizer, scheduler, parameters, samples, lock, index, rank):
    target = dose(lock, index)
    lr = float(optimizer.param_groups[0]["lr"])
    summed = torch.zeros((), device="cuda", dtype=torch.float32)
    occurrences = []
    optimizer.zero_grad(set_to_none=True)
    starts = wrapped.get_base_model().config.decoder_start_token_id
    for microstep in range(ACCUMULATION):
        position = occurrence(index, microstep, rank)
        audio, sample = samples[position]
        features, labels, evidence = encode_pinned(project, processor, audio, sample)
        expected = lock["inputs"][position]
        if expected != {"index": position, **evidence} or labels[0, 0].item() != starts:
            raise ValueError("Rank waveform, features, label or assigned microstep differs from the freeze")
        if not torch.isfinite(features).all():
            raise ValueError("Nonfinite native Whisper features")
        labels = labels[:, 1:].cuda()
        decoder = torch.cat((labels.new_full((1, 1), starts), labels[:, :-1]), dim=1)
        features = features.to(device="cuda", dtype=torch.bfloat16)
        with ddp.no_sync() if microstep == 0 else nullcontext():
            logits = ddp(input_features=features, decoder_input_ids=decoder, use_cache=False).logits.float()
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum")
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite supervised token loss")
            (loss * (WORLD / target["supervised_tokens"])).backward()
        summed += loss.detach()
        occurrences.append(expected)
    if any(p.grad is None for p in parameters):
        raise ValueError("Missing LoRA gradients after the synchronized microstep")
    norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
    if not norm > 0:
        raise ValueError("Zero LoRA gradient after distributed reduction")
    optimizer.step()
    scheduler.step()
    dist.all_reduce(summed)
    gathered = gather(dist, occurrences)
    expected = lock["inputs"][index * GLOBAL_BATCH:(index + 1) * GLOBAL_BATCH]
    actual = [item for micro in zip(*gathered, strict=True) for item in micro]
    if actual != expected:
        raise ValueError("Distributed occurrence coverage or ordering differs")
    return {"step": index + 1, "learning_rate": lr, "loss": float(summed) / target["supervised_tokens"],
            "gradient_norm": norm, "samples": len(actual), "dose": target, "occurrences": actual}


def save(torch, dist, target, spec_sha, lock_sha, topology, step, wrapped, adapter, frozen_pin, optimizer, scheduler, rank):
    if rank == 0:
        target.mkdir()
        wrapped.save_pretrained(target / "adapter", safe_serialization=True)
    dist.barrier()
    filename = target / f"rank-{rank}.pt"
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "python_rng": random.getstate(), "cpu_rng": torch.get_rng_state(),
                "device_rng": torch.cuda.get_rng_state()}, filename)
    own = {"rank": rank, "pid": os.getpid(), "state_sha256": checksum(filename),
           "adapter_sha256": parameters_sha(adapter), "frozen_sha256": frozen_pin,
           "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
    records = gather(dist, own)
    if len({row["adapter_sha256"] for row in records}) != 1 or len({row["frozen_sha256"] for row in records}) != 1:
        raise ValueError("Replicated Whisper parameters diverged")
    if rank == 0:
        write(target / "receipt.json", {"step": step, "next_occurrence": step * GLOBAL_BATCH,
            "accumulation_position": 0, "plan_sha256": spec_sha, "lock_sha256": lock_sha, "topology": topology,
            "ranks": records, "adapter_files": {name: checksum(target / "adapter" / name)
                for name in ("adapter_model.safetensors", "adapter_config.json")}})
    dist.barrier()


def restore(torch, saved, previous, adapter, frozen, optimizer, scheduler, rank):
    own = previous["ranks"][rank]
    if (own["rank"] != rank or own["pid"] == os.getpid() or parameters_sha(adapter) != own["adapter_sha256"]
            or parameters_sha(frozen) != own["frozen_sha256"]):
        raise ValueError("Fresh-rank adapter or frozen base identity differs")
    source = pinned(saved / f"rank-{rank}.pt", own["state_sha256"])
    state = torch.load(source, map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["device_rng"])
    if scheduler.last_epoch != 1 or len(optimizer.state) != len(adapter) or any(
            int(item["step"]) != 1 for item in optimizer.state.values()):
        raise ValueError("Restored optimizer step or scheduler cursor differs")


def worker(args, spec, spec_sha, lock, resumed, output):
    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    if int(os.environ["WORLD_SIZE"]) != WORLD or torch.version.hip != spec["hip"]:
        raise ValueError("Unexpected participant count or HIP build")
    step_identity(spec)
    local = device_identity(torch, rank, spec["node"])
    random.seed(spec["seed"])
    torch.manual_seed(spec["seed"])
    dist.init_process_group("nccl", timeout=timedelta(seconds=300))
    try:
        topology = gather(dist, local)
        if len({row["pci"] for row in topology}) != WORLD or [row["rank"] for row in topology] != list(range(WORLD)):
            raise ValueError("Eight distinct same-node device owners are required")
        proof = torch.tensor(rank + 1, device="cuda", dtype=torch.int32)
        dist.all_reduce(proof)
        if proof.item() != WORLD * (WORLD + 1) // 2:
            raise ValueError("Eight-rank collective check failed")
        if rank == 0:
            verify_model_files(spec)
        dist.barrier()
        order, samples = training_plan(args.project, spec)
        if order != lock["order_sha256"]:
            raise ValueError("Frozen release sampler order differs")
        saved = output / "checkpoint-1"
        if resumed:
            previous = at(saved / "receipt.json")
            if (previous["lock_sha256"] != args.lock_sha256 or previous["plan_sha256"] != spec_sha or
                    previous["topology"] != topology or previous["step"] != 1 or
                    previous["next_occurrence"] != GLOBAL_BATCH or previous["accumulation_position"] != 0):
                raise ValueError("Checkpoint does not bind the original topology and accumulation cursor")
            for name, pin in previous["adapter_files"].items():
                pinned(saved / "adapter" / name, pin)
        model = Path(spec["model_root"]).resolve(strict=True)
        processor, wrapped, ddp, adapter, frozen = load_model(spec, model, saved / "adapter" if resumed else None)
        parameters = [p for _, p in adapter]
        optimizer = torch.optim.AdamW(parameters, lr=spec["learning_rate"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=UPDATES)
        frozen_pin = parameters_sha(frozen)
        if resumed:
            restore(torch, saved, previous, adapter, frozen, optimizer, scheduler, rank)
        branch = "resume" if resumed else "continuous"
        name = output / f"{branch}-rank{rank}.json"
        before = parameters_sha(adapter)
        records = []
        for index in range(1 if resumed else 0, UPDATES):
            row = update(torch, dist, args.project, processor, wrapped, ddp, optimizer, scheduler,
                         parameters, samples, lock, index, rank)
            after = parameters_sha(adapter)
            if before == after:
                raise ValueError("An optimizer update did not change adapter tensors")
            records.append(dict(row, adapter_before=before, adapter_after=after))
            before = after
            if index == 0:
                save(torch, dist, saved, spec_sha, args.lock_sha256, topology, 1, wrapped, adapter,
                     frozen_pin, optimizer, scheduler, rank)
        if parameters_sha(frozen) != frozen_pin:
            raise ValueError("Frozen model changed during real updates")
        save(torch, dist, output / f"{branch}-final", spec_sha, args.lock_sha256, topology, UPDATES,
             wrapped, adapter, frozen_pin, optimizer, scheduler, rank)
        write(name, {"rank": rank, "rows": records, "pci": topology[rank]["pci"], "pid": os.getpid()})
    finally:
        dist.destroy_process_group()


def compare(output, step):
    import torch
    from safetensors.torch import load_file

    a, b = (output / name for name in ("continuous-final", "resume-final"))
    left, right = at(a / "receipt.json"), at(b / "receipt.json")
    if any(left[key] != right[key] for key in ("step", "plan_sha256", "lock_sha256", "topology",
                                               "next_occurrence", "accumulation_position")):
        raise ValueError("Final checkpoints do not bind the same topology, step and data")
    ordered, logs = [], {}
    for rank in range(WORLD):
        paths = [output / f"{name}-rank{rank}.json" for name in ("continuous", "resume")]
        row0, row1 = map(at, paths)
        logs.update({p.name: checksum(p) for p in paths})
        if ([row["step"] for row in row0["rows"]] != [1, 2] or
                [row["step"] for row in row1["rows"]] != [2] or row0["pid"] == row1["pid"] or
                any(record["rank"] != rank or record["pci"] != left["topology"][rank]["pci"]
                    for record in (row0, row1))):
            raise ValueError("Incomplete continuous or independently restarted rank")
        original, restored = row0["rows"][-1], row1["rows"][-1]
        if any(original[k] != restored[k] for k in ("occurrences", "dose", "learning_rate", "samples")):
            raise ValueError("Resumed rank did not repeat the exact sample order and optimizer schedule")
        if not math.isclose(original["loss"], restored["loss"], rel_tol=0.01, abs_tol=0.02):
            raise ValueError("Continuous and resumed token-average losses diverged")
        ordered.append(abs(original["loss"] - restored["loss"]))
        states = [torch.load(pinned(path / f"rank-{rank}.pt", md["ranks"][rank]["state_sha256"]),
                             map_location="cpu", weights_only=True)
                  for path, md in ((a, left), (b, right))]
        optim_a, optim_b = (state["optimizer"] for state in states)
        if (states[0]["scheduler"] != states[1]["scheduler"] or optim_a["param_groups"] != optim_b["param_groups"]
                or optim_a["state"].keys() != optim_b["state"].keys()):
            raise ValueError("Final optimizer or schedule schema differs")
        for key, values in optim_a["state"].items():
            torch.testing.assert_close(values, optim_b["state"][key], rtol=1e-4, atol=1e-6)
    trainers = [load_file(pinned(path / "adapter/adapter_model.safetensors",
                                md["adapter_files"]["adapter_model.safetensors"]))
                for path, md in ((a, left), (b, right))]
    torch.testing.assert_close(*trainers, rtol=1e-4, atol=1e-6)
    write(output / "result.json", {"step": step, "continuous_updates": UPDATES, "resumed_updates": 1,
                                  "global_batch": GLOBAL_BATCH, "pci": left["topology"],
                                  "maximum_replayed_loss_difference": max(ordered), "same_native_inputs": True,
                                  "rank_log_sha256": logs, "checkpoint_receipt_sha256": {
                                      path.name: checksum(path / "receipt.json")
                                      for path in (output / "checkpoint-1", a, b)},
                                  "adapter_and_all_optimizers_close": True, "gpu_job_terminal_verified": False})


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "pipeline", "continuous", "resume"))
    for field in ("project", "plan"):
        p.add_argument(field, type=Path)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--lock", type=Path)
    p.add_argument("--lock-sha256")
    args = p.parse_args()
    args.project = args.project.resolve(strict=True)
    spec = at(pinned(args.plan, args.plan_sha256))
    if args.phase == "freeze":
        lock = freeze(args.project, spec, args.plan_sha256)
        validate_lock(lock, args.plan_sha256)
        print(json.dumps(lock, allow_nan=False))
        return
    if args.lock is None or args.lock_sha256 is None:
        p.error("The separately verified dosage lock and its exact SHA-256 are required")
    lock = at(pinned(args.lock, args.lock_sha256))
    validate_lock(lock, args.plan_sha256)
    output = (args.project / spec["output"]).resolve()
    if not output.is_relative_to(args.project) or output == args.project:
        raise ValueError("Expected a new run below the shared project")
    if args.phase != "pipeline":
        worker(args, spec, args.plan_sha256, lock, args.phase == "resume", output)
        return
    step, cards = step_identity(spec)
    output.mkdir(mode=0o700)
    write(output / "submission.json", {"step": step, "slurm_gpu_ids": cards, "plan_sha256": args.plan_sha256,
          "lock_sha256": args.lock_sha256, "planned_updates": UPDATES, "planned_replay_updates": 1})
    for phase in ("continuous", "resume"):
        subprocess.run([sys.executable, "-B", "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
            "--nproc-per-node=8", __file__, phase, str(args.project), str(args.plan), "--plan-sha256",
            args.plan_sha256, "--lock", str(args.lock), "--lock-sha256", args.lock_sha256], check=True)
    compare(output, step)


if __name__ == "__main__":
    main()
