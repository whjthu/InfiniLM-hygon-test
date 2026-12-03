"""Compare a continuous Whisper LoRA run with a fresh process resumed at update eight."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

from audio_release_preflight import checksum, pinned, rows, under
from whisper_audio_update import batch_forward, encode, native_model, parameters_sha, write


def sample_order(project, spec):
    release = under(project, spec["release"])
    pinned(release / "receipt.json", spec["release_sha256"])
    assets = pinned(release / "assets.jsonl", spec["assets_sha256"])
    train = pinned(release / "train.jsonl", spec["train_sha256"])
    eligible = {}
    for item in rows(assets):
        if item["split"] == "train" and item["sample_rate"] == 16000 and 0 < item["frames"] <= 480000:
            if item["id"] in eligible:
                raise ValueError("Repeated source asset identity")
            eligible[item["id"]] = item
    priority = lambda key: sha256(f"{spec['seed']}:{key}".encode()).hexdigest()
    chosen = []
    speakers, pcm = set(), set()
    for key in sorted(eligible, key=priority):
        item = eligible[key]
        if item["speaker_group"] in speakers or item["pcm_sha256"] in pcm:
            continue
        chosen.append(key)
        speakers.add(item["speaker_group"])
        pcm.add(item["pcm_sha256"])
        if len(chosen) == spec["updates"]:
            break
    if len(chosen) != spec["updates"]:
        raise ValueError("Too few distinct speakers for the fixed training continuation test")
    wanted = set(chosen)
    supervised = {}
    for row in rows(train):
        key = row["id"]
        if key in wanted:
            if key in supervised:
                raise ValueError("Repeated supervised input")
            supervised[key] = row
    order = sha256("\n".join(chosen).encode()).hexdigest()
    return order, [(eligible[key], supervised[key]) for key in chosen]


def checkpoint(torch, path, wrapper, optimizer, scheduler, order, cursor, adapter, base_pin):
    with TemporaryDirectory(dir=path.parent, prefix=".whisper-checkpoint-") as folder:
        target = Path(folder) / "checkpoint"
        target.mkdir()
        wrapper.save_pretrained(target / "adapter", safe_serialization=True)
        state = target / "state.pt"
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "python_rng": random.getstate(), "host_rng": torch.get_rng_state(),
                    "device_rng": torch.cuda.get_rng_state()}, state)
        metadata = {"pid": os.getpid(), "optimizer_step": cursor, "next_index": cursor, "accumulation_position": 0,
                    "order_sha256": order, "state_sha256": checksum(state), "frozen_sha256": base_pin,
                    "adapter_sha256": parameters_sha(adapter),
                    "adapter_file_sha256": checksum(target / "adapter/adapter_model.safetensors"),
                    "adapter_config_sha256": checksum(target / "adapter/adapter_config.json")}
        write(target / "receipt.json", metadata)
        target.rename(path)
    return metadata


def train(project, spec, output, resume):
    import torch

    random.seed(spec["seed"])
    order, samples = sample_order(project, spec)
    halfway = spec["checkpoint_update"]
    saved = output / f"checkpoint-{halfway}"
    if resume:
        previous = json.loads((saved / "receipt.json").read_bytes())
        if (previous["pid"] == os.getpid() or previous["optimizer_step"] != halfway or previous["next_index"] != halfway
                or previous["accumulation_position"] != 0 or previous["order_sha256"] != order):
            raise ValueError("Expected a fresh process resuming the exact input plan at an optimizer boundary")
        pinned(saved / "adapter/adapter_model.safetensors", previous["adapter_file_sha256"])
        pinned(saved / "adapter/adapter_config.json", previous["adapter_config_sha256"])
    processor, base, wrapper, adapter, frozen, optimizer = native_model(spec, saved / "adapter" if resume else None)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=spec["updates"])
    base_pin = parameters_sha(frozen)
    if resume:
        if base_pin != previous["frozen_sha256"] or parameters_sha(adapter) != previous["adapter_sha256"]:
            raise ValueError("The restored adapter or frozen parameters differ")
        state = torch.load(pinned(saved / "state.pt", previous["state_sha256"]), map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["host_rng"])
        torch.cuda.set_rng_state(state["device_rng"])
        if (scheduler.last_epoch != halfway or len(optimizer.state) != len(adapter)
                or any(int(v["step"]) != halfway for v in optimizer.state.values())):
            raise ValueError("Restored optimizer or scheduler step differs")
    params = [tensor for _, tensor in adapter]
    start = halfway if resume else 0
    name = "resumed" if resume else "continuous"
    with (output / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
        for index in range(start, len(samples)):
            item, sample = samples[index]
            features, labels, evidence = encode(project, processor, item, sample, item["frames"])
            optimizer.zero_grad(set_to_none=True)
            _, loss = batch_forward(base, features, labels)
            loss.backward()
            if any(p.grad is None for p in params):
                raise ValueError("Missing adapter gradient")
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
            if not 0 < norm:
                raise ValueError("Expected positive finite adapter gradient")
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            step = index + 1
            row = dict(global_step=step, loss=float(loss.detach()), learning_rate=lr, gradient_norm=norm,
                       label_tokens=int(labels.numel()), **evidence)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            if step == halfway and not resume:
                checkpoint(torch, saved, wrapper, optimizer, scheduler, order, step, adapter, base_pin)
    if parameters_sha(frozen) != base_pin:
        raise ValueError("Frozen Whisper weights changed")
    result = checkpoint(torch, output / f"{name}-checkpoint-{spec['updates']}", wrapper, optimizer, scheduler,
                        order, spec["updates"], adapter, base_pin)
    write(output / f"{name}-exit.json", {**result, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                        "loss_sha256": checksum(output / f"{name}.jsonl")})


def compare(spec, output, step):
    import torch
    from safetensors.torch import load_file

    a = json.loads((output / "continuous-exit.json").read_bytes())
    b = json.loads((output / "resumed-exit.json").read_bytes())
    left = list(rows(pinned(output / "continuous.jsonl", a["loss_sha256"])))
    right = list(rows(pinned(output / "resumed.jsonl", b["loss_sha256"])))
    halfway, total = spec["checkpoint_update"], spec["updates"]
    if ([r["global_step"] for r in left] != list(range(1, total + 1))
            or [r["global_step"] for r in right] != list(range(halfway + 1, total + 1)) or a["pid"] == b["pid"]):
        raise ValueError("Incomplete training or fresh-process replay coverage")
    fields = ("sample_id_sha256", "pcm_sha256", "labels_sha256", "features_sha256", "learning_rate", "label_tokens")
    for original, restored in zip(left[halfway:], right, strict=True):
        if any(original[k] != restored[k] for k in fields):
            raise ValueError("The resumed example, labels, features or schedule differs")
        if not math.isclose(original["loss"], restored["loss"], rel_tol=0.01, abs_tol=0.02):
            raise ValueError(f"The resumed loss diverged at step {original['global_step']}")
    continuous_path, resumed_path = (output / f"{name}-checkpoint-{total}" for name in ("continuous", "resumed"))
    weights = [load_file(pinned(path / "adapter/adapter_model.safetensors", binding["adapter_file_sha256"]))
               for path, binding in ((continuous_path, a), (resumed_path, b))]
    state = [torch.load(pinned(path / "state.pt", binding["state_sha256"]), map_location="cpu", weights_only=True)
             for path, binding in ((continuous_path, a), (resumed_path, b))]
    if (weights[0].keys() != weights[1].keys() or state[0]["scheduler"] != state[1]["scheduler"]
            or state[0]["optimizer"]["param_groups"] != state[1]["optimizer"]["param_groups"]
            or state[0]["optimizer"]["state"].keys() != state[1]["optimizer"]["state"].keys()):
        raise ValueError("Final checkpoint schema or schedule differs")
    for key in weights[0]:
        torch.testing.assert_close(weights[0][key], weights[1][key], rtol=1e-4, atol=1e-6)
    for key, values in state[0]["optimizer"]["state"].items():
        torch.testing.assert_close(values, state[1]["optimizer"]["state"][key], rtol=1e-4, atol=1e-6)
    write(output / "result.json", {"step": step, "updates": total, "replayed_updates": len(right), "midpoint": halfway,
                                  "restart_same_input_and_schedule": True, "checkpoint_parameters_bitwise_equal":
                                  a["adapter_sha256"] == b["adapter_sha256"], "continuous": a, "resumed": b,
                                  "final_adapter_and_optimizer_close": True,
                                  "max_replayed_loss_difference": max(abs(x["loss"] - y["loss"])
                                                                       for x, y in zip(left[halfway:], right, strict=True))})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pipeline", "continuous", "resume"))
    for key in ("project", "plan", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    args.project = args.project.resolve(strict=True)
    spec = json.loads(pinned(args.plan, args.plan_sha256).read_bytes())
    job, number = os.environ["SLURM_JOB_ID"], os.environ["SLURM_STEP_ID"]
    if job != spec["parent"] or not number.isdecimal():
        raise ValueError("Expected a numbered Slurm step of the claimed parent")
    if args.phase != "pipeline":
        return train(args.project, spec, args.output, args.phase == "resume")
    step = f"{job}.{number}"
    write(args.output / "submission.json", {"step": step, "cards": 1, "updates": spec["updates"],
                                            "restart_at": spec["checkpoint_update"]})
    for phase in ("continuous", "resume"):
        subprocess.run([sys.executable, "-B", __file__, phase, str(args.project), str(args.plan), str(args.output),
                        "--plan-sha256", args.plan_sha256], check=True)
    compare(spec, args.output, step)


if __name__ == "__main__":
    main()
