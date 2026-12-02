"""Resolve a pinned archived Gemma LoRA for a fresh training run."""

import json
from hashlib import sha256
from pathlib import Path
import re


def file_hash(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_document(path, expected):
    if not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise ValueError("Expected an exact SHA-256")
    if file_hash(path) != expected:
        raise ValueError(f"Archived initializer identity changed: {path.name}")
    return json.loads(path.read_bytes())


def below(project, relative):
    candidate = (project / relative).resolve(strict=True)
    if Path(relative).is_absolute() or not candidate.is_relative_to(project):
        raise ValueError("Model initializer must stay in the shared project")
    return candidate


def resolve(project, runtime, flags, model, *, verify_weights):
    init = runtime.get("training_initializer")
    if init is None:
        return None
    if model != "gemma" or not isinstance(init, dict) or set(init) != {"training_step", "model_card_sha256"}:
        raise ValueError("Expected a Gemma archived initializer declaration")
    handle = init["training_step"]
    if not isinstance(handle, str) or not re.fullmatch(r"[0-9]+\.[0-9]+", handle):
        raise ValueError("Expected the original numbered training step")
    archive = below(project, "models/domain-model-archive/" + handle)
    card = checked_document(archive / "model-card.json", init["model_card_sha256"])
    if card["state"] != "ARCHIVED" or card["slurm_step"] != handle or card["model"] != "Gemma-3-4B-IT":
        raise ValueError("Archived initializer does not belong to the expected model and step")
    recipe = checked_document(below(project, card["recipe"]), card["recipe_sha256"])
    if recipe["model"] != model:
        raise ValueError("Archived training recipe names a different model")
    original = checked_document(below(project, card["training_dir"]) / "runtime.json", recipe["runtime"])
    if Path(original["model"]).resolve() != runtime["model"]:
        raise ValueError("Archived initializer uses a different base model")
    pins = card["adapter_files_sha256"]
    if set(pins) != {"adapter_config.json", "adapter_model.safetensors"}:
        raise ValueError("Archive must pin the LoRA configuration and weights")
    cfg = checked_document(archive / "adapter_config.json", pins["adapter_config.json"])
    if (cfg.get("peft_type") != "LORA" or cfg.get("task_type") != "CAUSAL_LM" or cfg.get("modules_to_save")
            or cfg.get("bias", "none") != "none" or cfg.get("r") != int(flags["--lora_rank"])
            or cfg.get("lora_alpha") != int(flags["--lora_alpha"]) or cfg.get("lora_dropout") != float(flags["--lora_dropout"])):
        raise ValueError("Archive adapter is incompatible with the pinned Gemma LoRA recipe")
    weights = archive / "adapter_model.safetensors"
    if verify_weights and file_hash(weights) != pins[weights.name]:
        raise ValueError("Archived adapter weights changed")
    return dict(init, path=str(archive), adapter_files_sha256=pins)


def verify_loaded(model, optimizer, step, source, trainable_count):
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    if step != 0 or optimizer is None or len(optimizer.state):
        raise ValueError("Archived initialization needs step zero and an empty optimizer")
    path = Path(source["path"]) / "adapter_model.safetensors"
    if file_hash(path) != source["adapter_files_sha256"][path.name]:
        raise ValueError("Archived weights changed before the first update")
    pinned = load_file(path)
    actual = get_peft_model_state_dict(model)
    if not pinned or actual.keys() != pinned.keys() or len(pinned) != trainable_count:
        raise ValueError("Loaded adapter tensors or trainable scope differ from the archive")
    for name, value in actual.items():
        if not torch.equal(value.detach().cpu(), pinned[name].to(dtype=value.dtype)):
            raise ValueError("Loaded adapter values differ before the first update")
    return dict(source, matched_tensors=trainable_count, optimizer_initial_entries=0)
