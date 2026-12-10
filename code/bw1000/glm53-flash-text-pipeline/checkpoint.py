"""Stream the public BF16 Flash text checkpoint into its original layer layout."""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re


TEXT = "model.language_model."
LAYER = re.compile(r"model\.language_model\.layers\.(\d+)\.")
TRANSFORMERS_VERSION = "5.20.2"


@dataclass(frozen=True)
class Copy:
    source: str
    target: str
    index: tuple = ()


def split_layers(layer_count, world_size, rank):
    if not 0 <= rank < world_size <= layer_count:
        raise ValueError("Each pipeline stage must own at least one layer")
    base, remainder = divmod(layer_count, world_size)
    start = rank * base + min(rank, remainder)
    return range(start, start + base + (rank < remainder))


def read_index(directory):
    index = directory / "model.safetensors.index.json"
    return json.loads(index.read_bytes())["weight_map"]


def raw_name(name):
    for prefix, raw in (("attn_hc.", "hc_attn_"), ("ffn_hc.", "hc_ffn_")):
        if name.startswith(prefix):
            return raw + name.removeprefix(prefix)
    return name.replace("self_attn.forget_gate.", "self_attn.")


def layer_plan(source_prefix, targets, weight_map, config):
    """Use the 5.20.2 checkpoint conversion with bounded, direct slices."""
    copies = []
    for name, target in targets.items():
        direct = source_prefix + raw_name(name)
        if direct in weight_map:
            copies.append(Copy(direct, name))
            continue
        if name == "mlp.experts.gate_up_proj":
            width = config.moe_intermediate_size
            for expert in range(target.shape[0]):
                for half, projection in enumerate(("gate", "up")):
                    key = f"{source_prefix}mlp.experts.{expert}.{projection}_proj.weight"
                    copies.append(Copy(key, name, (expert, slice(half * width, (half + 1) * width))))
        elif name == "mlp.experts.down_proj":
            for expert in range(target.shape[0]):
                copies.append(Copy(f"{source_prefix}mlp.experts.{expert}.down_proj.weight", name, (expert,)))
        elif name == "self_attn.conv1d.weight":
            widths = (config.linear_num_heads * config.linear_head_dim,) * 3
            if sum(widths) != target.shape[0]:
                raise ValueError(f"Unexpected combined KDA convolution width for {source_prefix}")
            offset = 0
            for component, width in zip("qkv", widths):
                copies.append(Copy(f"{source_prefix}self_attn.{component}_conv1d.weight",
                                   name, (slice(offset, offset + width),)))
                offset += width
        else:
            raise ValueError(f"No checkpoint mapping for {direct}")
    source = {copy.source for copy in copies}
    available = {key for key in weight_map if key.startswith(source_prefix)}
    unmatched = available - source
    unsupported = {key for key in unmatched if not key.removeprefix(source_prefix).startswith("shared_head.")}
    if source - available or unsupported:
        raise ValueError(f"{source_prefix} missing {sorted(source - available)[:8]}, unexpected {sorted(unsupported)[:8]}")
    return copies


def parameters(module):
    return {**dict(module.named_parameters()),
            **{key: value for key, value in module.named_buffers() if key in module.state_dict()}}


def stream_weights(directory, weight_map, assignments, device, on_shard=None):
    import torch
    from safetensors import safe_open

    by_shard = defaultdict(list)
    for module, copies in assignments:
        targets = parameters(module)
        for copy in copies:
            by_shard[weight_map[copy.source]].append((module, targets[copy.target], copy))

    placed = {}
    total_bytes = 0
    names = set()
    shard_bytes = {}
    for shard, copies in sorted(by_shard.items()):
        path = (directory / shard).resolve(strict=True)
        if path.parent != directory.resolve():
            raise ValueError(f"Checkpoint shard is outside model directory: {shard}")
        with safe_open(str(path), framework="pt", device="cpu") as archive:
            count = 0
            for module, expected, copy in copies:
                weight = archive.get_tensor(copy.source)
                if weight.dtype not in (torch.bfloat16, torch.float32):
                    raise ValueError(f"Expected BF16 or FP32 weight for {copy.source}, got {weight.dtype}")
                key = (module, copy.target)
                if key not in placed:
                    tensor = torch.empty(expected.shape, dtype=weight.dtype, device=device)
                    parent_name, _, attr = copy.target.rpartition(".")
                    parent = module.get_submodule(parent_name) if parent_name else module
                    if isinstance(expected, torch.nn.Parameter):
                        tensor = torch.nn.Parameter(tensor, requires_grad=False)
                    setattr(parent, attr, tensor)
                    placed[key] = tensor
                destination = placed[key][copy.index]
                if destination.shape != weight.shape or destination.dtype != weight.dtype:
                    raise ValueError(f"Tensor mismatch for {copy.source}: {weight.shape}/{weight.dtype} → "
                                     f"{destination.shape}/{destination.dtype}")
                destination.copy_(weight)
                count += weight.nbytes
                names.add(copy.source)
            shard_bytes[shard] = count
            total_bytes += count
        if on_shard is not None:
            on_shard(shard, count, total_bytes)
    return {"source_tensors": len(names), "source_tensor_bytes": total_bytes,
            "source_shard_bytes": shard_bytes}


def load_config(directory):
    import transformers
    from transformers import Glm5NextConfig

    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(f"Flash adapter requires Transformers {TRANSFORMERS_VERSION}")
    raw = json.loads((Path(directory) / "config.json").read_bytes())
    if (raw.get("model_type") != "glm5_next" or raw.get("quantization_config") or
            raw.get("architectures") != ["Glm5NextForConditionalGeneration"]):
        raise ValueError("Expected the official unquantized GLM-5.3-Flash checkpoint")
    config = Glm5NextConfig.from_dict(raw)
    text = config.text_config
    text._attn_implementation = "eager"
    text._experts_implementation = "eager"
    if text.tie_word_embeddings or config.tie_word_embeddings:
        raise ValueError("The Flash pipeline requires the separate official lm_head")
    for index, kind in enumerate(text.layer_types):
        if kind != "linear_attention" and text.indexer_types[index] != "full":
            raise ValueError("Pipeline boundaries require independently computed sparse indices")
    return config
