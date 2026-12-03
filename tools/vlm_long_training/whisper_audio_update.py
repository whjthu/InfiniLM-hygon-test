"""Qualify one Whisper LoRA optimizer update and restore it in a fresh process."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from audio_release_preflight import checksum, pinned, read_flac, rows, under


def write(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, allow_nan=False)
        output.write("\n")


def parameters_sha(parameters):
    import torch

    state = sha256()
    for name, tensor in parameters:
        state.update(name.encode("utf-8") + b"\0")
        state.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return state.hexdigest()


def inputs(project, spec, processor):
    release = under(project, spec["release"])
    pinned(release / "receipt.json", spec["release_sha256"])
    assets = pinned(release / "assets.jsonl", spec["assets_sha256"])
    train = pinned(release / "train.jsonl", spec["train_sha256"])
    item = next(row for row in rows(assets) if row["split"] == "train")
    sample, = [row for row in rows(train) if row["id"] == item["id"]]
    return encode(project, processor, item, sample, spec["frames"])


def encode(project, processor, item, sample, expected_frames):
    import numpy as np

    if [m["role"] for m in sample["messages"]] != ["user", "assistant"] or sample["audios"] != [item["audio"]]:
        raise ValueError("Expected the complete pinned supervised ASR sample")
    media = pinned(under(project, item["audio"]), item["sha256"])
    frames, rate, pcm, _ = read_flac(media, item)
    if (frames, rate) != (expected_frames, 16000) or sha256(pcm).hexdigest() != item["pcm_sha256"]:
        raise ValueError("The fixed audio sample differs from the CPU preflight")
    signal = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    features = processor(signal, sampling_rate=rate, return_tensors="pt").input_features
    processor.tokenizer.set_prefix_tokens(language="english", task="transcribe")
    labels = processor.tokenizer(sample["messages"][1]["content"], return_tensors="pt").input_ids
    return features, labels, {
        "pcm_sha256": item["pcm_sha256"], "frames": frames, "sample_rate": rate,
        "sample_id_sha256": sha256(item["id"].encode()).hexdigest(),
        "features_sha256": sha256(features.contiguous().numpy().tobytes()).hexdigest(),
        "labels_sha256": sha256(labels.contiguous().numpy().tobytes()).hexdigest(),
    }


def native_model(spec, adapter_path=None):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if torch.cuda.device_count() != 1 or torch.version.hip != spec["hip"]:
        raise ValueError("Expected the pinned HIP build with exactly one visible DCU")
    torch.manual_seed(spec["seed"])
    root = Path(spec["model_root"])
    for name, binding in spec["model_assets"].items():
        file = root / name
        if file.stat().st_size != binding["bytes"]:
            raise ValueError(f"Pinned Whisper asset size changed: {name}")
        pinned(file, binding["sha256"])
    processor = WhisperProcessor.from_pretrained(root, local_files_only=True)
    base = WhisperForConditionalGeneration.from_pretrained(
        root, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval().requires_grad_(False)
    if adapter_path is not None:
        wrapper = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
    else:
        wrapper = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                                   target_modules=["q_proj", "v_proj"], bias="none"))
    wrapper.eval()
    adapter = [(name, tensor) for name, tensor in wrapper.named_parameters() if tensor.requires_grad]
    frozen = [(name, tensor) for name, tensor in wrapper.named_parameters() if not tensor.requires_grad]
    if not adapter or any("lora_" not in name for name, _ in adapter):
        raise ValueError("Unexpected unfrozen Whisper parameter")
    for section in (".encoder.", ".decoder."):
        if not any(section in name for name, _ in adapter):
            raise ValueError("Expected attention adapters in both encoder and decoder")
    optimizer = torch.optim.AdamW([tensor for _, tensor in adapter], lr=spec["learning_rate"])
    return processor, base, wrapper, adapter, frozen, optimizer


def batch_forward(base, features, labels):
    import torch

    if features.shape != (1, 128, 3000) or not torch.isfinite(features).all():
        raise ValueError("Unexpected native Whisper input")
    starts = base.config.decoder_start_token_id
    if labels.shape[1] < 3 or labels[0, 0].item() != starts:
        raise ValueError("Unexpected tokenizer language/task prefix")
    labels = labels[:, 1:].cuda()
    decoder = torch.cat((labels.new_full((1, 1), starts), labels[:, :-1]), dim=1)
    features = features.to(device="cuda", dtype=torch.bfloat16)

    logits = base(input_features=features, decoder_input_ids=decoder, use_cache=False).logits.float()
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten())
    if not torch.isfinite(logits).all() or not torch.isfinite(loss):
        raise ValueError("Nonfinite Whisper forward")
    return logits, loss


def setup(project, spec, output, restore):
    processor, base, wrapper, adapter, frozen, optimizer = native_model(spec, output / "adapter" if restore else None)
    features, labels, evidence = inputs(project, spec, processor)

    def forward():
        return batch_forward(base, features, labels)

    return wrapper, adapter, frozen, optimizer, forward, evidence


def update(project, spec, output):
    import torch

    model, adapter, frozen, optimizer, forward, evidence = setup(project, spec, output, False)
    base_before = parameters_sha(frozen)
    before = parameters_sha(adapter)
    with torch.no_grad():
        initial, initial_loss = forward()
        repeated, _ = forward()
        torch.testing.assert_close(initial, repeated, rtol=0.01, atol=0.04)
    logits, loss = forward()
    torch.testing.assert_close(initial, logits, rtol=0.01, atol=0.04)
    loss.backward()
    grads = [tensor for _, tensor in adapter]
    if any(t.grad is None or not torch.isfinite(t.grad).all() for t in grads):
        raise ValueError("Missing or nonfinite Whisper LoRA gradient")
    norm = float(torch.nn.utils.clip_grad_norm_(grads, 1.0, error_if_nonfinite=True))
    post_clip = math.sqrt(sum(float(t.grad.float().square().sum()) for t in grads))
    if not 0 < norm or not 0 < post_clip <= 1.001:
        raise ValueError("Whisper clipping did not produce a finite nonzero gradient")
    optimizer.step()
    after = parameters_sha(adapter)
    if after == before or parameters_sha(frozen) != base_before:
        raise ValueError("Adapter did not update or frozen weights changed")
    model.save_pretrained(output / "adapter", safe_serialization=True)
    with torch.no_grad():
        updated, updated_loss = forward()
    torch.save({"optimizer": optimizer.state_dict(), "logits": updated.cpu(), "fixed_input": evidence}, output / "state.pt")
    write(output / "loss.jsonl", {"global_step": 1, "loss": float(initial_loss), "learning_rate": spec["learning_rate"],
                                  "pre_clip_gradient": norm, "post_clip_gradient": post_clip})
    write(output / "update.json", {"pid": os.getpid(), "global_step": 1, "adapter_tensors": len(adapter),
                                  "frozen_sha256": base_before, "adapter_before": before, "adapter_after": after,
                                  "state_sha256": checksum(output / "state.pt"), "updated_loss": float(updated_loss),
                                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "input": evidence})


def restore(project, spec, output):
    import torch

    original = json.loads((output / "update.json").read_bytes())
    if original["pid"] == os.getpid():
        raise ValueError("Restore must run in a new process")
    saved = torch.load(pinned(output / "state.pt", original["state_sha256"]), map_location="cpu", weights_only=True)
    _, adapter, frozen, optimizer, forward, evidence = setup(project, spec, output, True)
    optimizer.load_state_dict(saved["optimizer"])
    if (saved["fixed_input"] != evidence or parameters_sha(adapter) != original["adapter_after"]
            or parameters_sha(frozen) != original["frozen_sha256"]
            or len(optimizer.state) != len(adapter) or any(int(s["step"]) != 1 for s in optimizer.state.values())):
        raise ValueError("Fresh process did not restore the exact data, tensors and optimizer step")
    with torch.no_grad():
        logits, loss = forward()
        torch.testing.assert_close(saved["logits"], logits.cpu(), rtol=0.01, atol=0.04)
    write(output / "readback.json", {"training_pid": original["pid"], "readback_pid": os.getpid(),
                                    "optimizer_states": len(optimizer.state), "global_step": 1,
                                    "reloaded_loss": float(loss), "same_input_logit_check": True})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pipeline", "update", "restore"))
    for name in ("project", "plan", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    spec = json.loads(pinned(args.plan, args.plan_sha256).read_bytes())
    step = os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"]
    if step.split(".")[0] != spec["parent"] or not step.split(".")[1].isdecimal():
        raise ValueError("Unexpected Slurm step identity")
    if args.stage == "pipeline":
        write(args.output / "submission.json", {"step": step, "cards": 1, "planned_updates": 1})
        for phase in ("update", "restore"):
            subprocess.run([sys.executable, "-B", __file__, phase, str(args.project), str(args.plan),
                            str(args.output), "--plan-sha256", args.plan_sha256], check=True)
    else:
        (update if args.stage == "update" else restore)(args.project, spec, args.output)


if __name__ == "__main__":
    main()
