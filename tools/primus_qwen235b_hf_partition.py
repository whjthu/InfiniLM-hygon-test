"""Read the original Qwen 235B checkpoint directly into a local Megatron partition."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

from check_qwen235b_lora_preflight import MODEL, SHARD, inspect_identity, require


@dataclass(frozen=True)
class Copy:
    source: str
    target: str
    shape: tuple[int, ...]
    source_index: tuple[slice, ...] = ()
    target_index: tuple[slice, ...] = ()


def layer_bounds(pipeline_size: int, pipeline_rank: int) -> tuple[int, int]:
    depth = MODEL["num_hidden_layers"]
    require(0 <= pipeline_rank < pipeline_size <= depth, "Invalid pipeline rank")
    low, extra = divmod(depth, pipeline_size)
    start = pipeline_rank * low + min(max(pipeline_rank - 1, 0), extra)
    return start, start + low + int(0 < pipeline_rank <= extra)


def rank_plan(*, pp: int, pp_rank: int, tp: int, tp_rank: int, ep: int, ep_rank: int,
              padded_vocab: int, fused_input_norm: bool = False) -> tuple[list[Copy], dict[str, tuple]]:
    """Use sequential experts with ETP1 and Megatron's per-group Q/K/V interleave."""
    lo, hi = layer_bounds(pp, pp_rank)
    hidden, vocab, experts = (MODEL[x] for x in ("hidden_size", "vocab_size", "num_experts"))
    heads, groups, head = (MODEL[x] for x in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    intermediate = MODEL["moe_intermediate_size"]
    require(0 <= ep_rank < ep and experts % ep == 0, "Expert ranks must evenly split the original experts")
    require(0 <= tp_rank < tp and groups % tp == 0 and padded_vocab >= vocab and padded_vocab % tp == 0,
            "Tensor ranks must evenly split the original KV groups and padded vocabulary")
    copies = []
    targets = {}

    def add(source, target, shape, target_shape=None, source_index=(), target_index=()):
        final_shape = shape if target_shape is None else target_shape
        require(targets.setdefault(target, final_shape) == final_shape, "Inconsistent target shape")
        copies.append(Copy(source, target, shape, source_index, target_index))

    vocab_rows = padded_vocab // tp
    local_start = tp_rank * vocab_rows
    if pp_rank == 0 or pp_rank == pp - 1:
        live_rows = min(vocab_rows, vocab - local_start)
        require(live_rows > 0, "A tensor shard cannot consist entirely of vocabulary padding")
        for present, source, target in (
            (pp_rank == 0, "model.embed_tokens.weight", "embedding.word_embeddings.weight"),
            (pp_rank == pp - 1, "lm_head.weight", "output_layer.weight"),
        ):
            if present:
                add(source, target, (vocab, hidden), (vocab_rows, hidden),
                    (slice(local_start, local_start + live_rows),), (slice(0, live_rows),))
    if pp_rank == pp - 1:
        add("model.norm.weight", "decoder.final_layernorm.weight", (hidden,))

    groups_per_rank = groups // tp
    heads_per_group = heads // groups
    q_rows = head * heads_per_group
    qkv_rows = q_rows + 2 * head
    attn_width = heads * head // tp
    experts_per_rank = experts // ep
    for global_layer in range(lo, hi):
        source = f"model.layers.{global_layer}."
        target = f"decoder.layers.{global_layer - lo}."
        input_norm = "self_attention.linear_qkv.layer_norm_weight" if fused_input_norm else "input_layernorm.weight"
        add(source + "input_layernorm.weight", target + input_norm, (hidden,))
        add(source + "post_attention_layernorm.weight", target + "pre_mlp_layernorm.weight", (hidden,))
        add(source + "self_attn.q_norm.weight", target + "self_attention.q_layernorm.weight", (head,))
        add(source + "self_attn.k_norm.weight", target + "self_attention.k_layernorm.weight", (head,))
        add(source + "mlp.gate.weight", target + "mlp.router.weight", (experts, hidden))
        add(source + "self_attn.o_proj.weight", target + "self_attention.linear_proj.weight",
            (hidden, heads * head), (hidden, attn_width),
            (slice(None), slice(tp_rank * attn_width, (tp_rank + 1) * attn_width)))
        for group_local in range(groups_per_rank):
            group = tp_rank * groups_per_rank + group_local
            row = group_local * qkv_rows
            for projection, n, width, offset in (
                ("q", heads * head, q_rows, 0), ("k", groups * head, head, q_rows),
                ("v", groups * head, head, q_rows + head),
            ):
                add(source + f"self_attn.{projection}_proj.weight", target + "self_attention.linear_qkv.weight",
                    (n, hidden), (groups_per_rank * qkv_rows, hidden),
                    (slice(group * width, (group + 1) * width),),
                    (slice(row + offset, row + offset + width),))
        for local_expert in range(experts_per_rank):
            expert = ep_rank * experts_per_rank + local_expert
            origin = source + f"mlp.experts.{expert}."
            dest = target + f"mlp.experts.local_experts.{local_expert}."
            add(origin + "gate_proj.weight", dest + "linear_fc1.weight", (intermediate, hidden),
                (intermediate * 2, hidden), target_index=(slice(0, intermediate),))
            add(origin + "up_proj.weight", dest + "linear_fc1.weight", (intermediate, hidden),
                (intermediate * 2, hidden), target_index=(slice(intermediate, intermediate * 2),))
            add(origin + "down_proj.weight", dest + "linear_fc2.weight", (hidden, intermediate))
    return copies, targets


def validate_tensor_names(mapping, copies) -> None:
    missing = sorted({item.source for item in copies} - mapping.keys())
    require(not missing, f"Checkpoint index omits required tensors: {missing[:5]}")


def copy_rank_weights(parameters, model: Path, mapping, copies, targets) -> dict:
    """Copy mapped BF16 slices to already allocated rank-local storage using one open shard at a time."""
    import torch
    from safetensors import safe_open

    validate_tensor_names(mapping, copies)
    require(set(parameters) == set(targets), "Live Megatron base parameter names differ from the loading plan")
    for name, param in parameters.items():
        require(tuple(param.shape) == targets[name] and param.dtype == torch.bfloat16 and not param.is_meta,
                f"Unexpected destination dtype, shape or allocation for {name}")
    by_file = defaultdict(list)
    for item in copies:
        by_file[mapping[item.source]].append(item)
    model = model.resolve(strict=True)
    paths = {}
    for file in by_file:
        if not SHARD.fullmatch(file):
            raise ValueError(f"Unexpected source shard name: {file}")
        actual = (model / file).resolve(strict=True)
        require(actual.parent == model, f"Shard path escapes the model root: {file}")
        paths[file] = actual
    consumed = 0
    max_slice = 0
    with torch.no_grad():
        for name in ("embedding.word_embeddings.weight", "output_layer.weight"):
            if name in parameters:
                parameters[name].zero_()  # Any rank-local padded vocabulary rows remain zero.
        for file, entries in by_file.items():
            with safe_open(paths[file], framework="pt", device="cpu") as shard:
                for item in entries:
                    value = shard.get_slice(item.source)
                    require(tuple(value.get_shape()) == item.shape and value.get_dtype() == "BF16",
                            f"Unexpected source metadata for {item.source}")
                    part = value[item.source_index or (slice(None),)]
                    dest = parameters[item.target][item.target_index or (slice(None),)]
                    require(dest.shape == part.shape, f"Shape differs while copying {item.source}")
                    dest.copy_(part)
                    size = part.numel() * part.element_size()
                    consumed += size
                    max_slice = max(max_slice, size)
                    del part, dest
    return {"rank_tensor_copies": len(copies), "shards_opened": len(paths),
            "copied_tensor_bytes": consumed, "largest_logical_source_slice_bytes": max_slice}


def load_megatron_rank(model, checkpoint: Path, *, config_sha: str, index_sha: str,
                       pp: int, tp: int, ep: int, padded_vocab: int) -> dict:
    """Use the initialized Megatron rank groups to load the unwrapped BF16 base model."""
    from megatron.core import parallel_state

    require(parallel_state.model_parallel_is_initialized(), "Initialize the real Megatron groups before loading")
    require(parallel_state.get_pipeline_model_parallel_world_size() == pp
            and parallel_state.get_tensor_model_parallel_world_size() == tp
            and parallel_state.get_expert_model_parallel_world_size() == ep
            and parallel_state.get_expert_tensor_parallel_world_size() == 1,
            "Live tensor, pipeline or expert groups differ from the load plan")
    require(parallel_state.get_virtual_pipeline_model_parallel_world_size() in (None, 1),
            "The loader requires one contiguous pipeline stage per rank")
    pp_rank = parallel_state.get_pipeline_model_parallel_rank()
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    ep_rank = parallel_state.get_expert_model_parallel_rank()
    copies, targets = rank_plan(
        pp=pp, pp_rank=pp_rank, tp=tp, tp_rank=tp_rank, ep=ep, ep_rank=ep_rank, padded_vocab=padded_vocab
    )
    _, _, index = inspect_identity(checkpoint, config_sha, index_sha)
    report = copy_rank_weights(dict(model.named_parameters()), checkpoint, index["weight_map"], copies, targets)
    return {"pp_rank": pp_rank, "tp_rank": tp_rank, "ep_rank": ep_rank,
            "layer_range": layer_bounds(pp, pp_rank), **report}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--index-sha256", required=True)
    parser.add_argument("--pp", type=int, required=True)
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--ep", type=int, required=True)
    parser.add_argument("--padded-vocab", type=int, required=True)
    args = parser.parse_args()
    _, measured_index, index = inspect_identity(args.model, args.config_sha256, args.index_sha256)
    mapping = index["weight_map"]
    covered = set()
    by_stage = []
    for pp_rank in range(args.pp):
        stage = set()
        for ep_rank in range(args.ep):
            # The source names are identical at each TP rank; only source slices differ.
            copies, _ = rank_plan(pp=args.pp, pp_rank=pp_rank, tp=args.tp, tp_rank=0,
                                  ep=args.ep, ep_rank=ep_rank, padded_vocab=args.padded_vocab)
            stage.update(item.source for item in copies)
        require(not stage & covered, "A source tensor is assigned to more than one pipeline stage")
        covered.update(stage)
        by_stage.append({"layers": layer_bounds(args.pp, pp_rank), "source_tensors": len(stage)})
    require(covered == set(mapping), "The rank plans do not preserve the exact original source index")
    print(json.dumps({"index_sha256": measured_index, "covered_tensors": len(covered), "stages": by_stage,
                      "checkpoint_payload_bytes_read": 0}, sort_keys=True))


if __name__ == "__main__":
    main()
