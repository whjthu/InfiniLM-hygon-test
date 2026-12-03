"""Exercise natural top-2048 pruning over 2051 real provider-computed K/V positions."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
from time import monotonic

from check_glm53_original_bf16_indexshare_pair import LAYERS, PROVIDER, progress, read_attention_shards
from check_primus_dtk_provider import read_pinned


TOTAL = 2051
CHUNK = 128


def exercise(config, sources):
    import resource
    import torch
    from safetensors import safe_open
    import transformers
    from transformers.cache_utils import DynamicCache
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaAttention, GlmMoeDsaRotaryEmbedding

    if transformers.__version__ != "5.15.0" or torch.cuda.is_available():
        raise ValueError("Expected the original Transformers 5.15.0 zero-DCU validation path")
    read_pinned(Path(inspect.getfile(GlmMoeDsaAttention)), PROVIDER)
    cfg = GlmMoeDsaConfig.from_dict(config)
    cfg._attn_implementation = "eager"
    if tuple(cfg.indexer_types[2:4]) != ("full", "shared") or cfg.index_topk != 2048:
        raise ValueError("The original owner, shared consumer or top-k changed")
    with torch.device("meta"):
        owner, consumer = (GlmMoeDsaAttention(cfg, layer_idx=idx) for idx in LAYERS)
    if owner.indexer is None or consumer.indexer is not None:
        raise ValueError("The native owner/shared topology changed")
    bytes_by_layer = {}
    for layer, module in zip(LAYERS, (owner, consumer), strict=True):
        shard, names = sources[layer]
        if names.keys() != module.state_dict().keys():
            raise ValueError("The published attention weight names differ from the provider")
        with safe_open(shard, framework="pt", device="cpu") as archive:
            values = {param: archive.get_tensor(source) for param, source in names.items()}
        if any(value.dtype != torch.bfloat16 for value in values.values()):
            raise ValueError("The frozen original attention tensors are not all BF16")
        module.load_state_dict(values, strict=True, assign=True)
        module.requires_grad_(False).eval()
        bytes_by_layer[layer] = sum(t.numel() * t.element_size() for t in values.values())
        progress("layer_materialized", layer=layer, bytes=bytes_by_layer[layer])

    generator = torch.Generator(device="cpu").manual_seed(5302051)
    hidden = torch.randn((1, TOTAL, cfg.hidden_size), generator=generator).mul_(0.125).bfloat16()
    rotary = GlmMoeDsaRotaryEmbedding(cfg)
    cache = DynamicCache(config=cfg)

    def context(first, stop):
        position = torch.arange(first, stop).reshape(1, -1)
        x = hidden[:, first:stop]
        causal = torch.zeros((1, 1, stop - first, stop), dtype=torch.float32)
        causal.masked_fill_(torch.arange(stop)[None, :] > position.T, float("-inf"))
        return x, position, rotary(x, position), causal

    def owner_forward(first, stop, live):
        x, position, rope, mask = context(first, stop)
        y, _, indices = owner(x, rope, mask, past_key_values=live, position_ids=position)
        return x + y, position, rope, mask, indices

    started = monotonic()
    with torch.no_grad():
        for first in range(0, TOTAL - 1, CHUNK):
            stop = min(TOTAL - 1, first + CHUNK)
            x, position, rope, mask, selected = owner_forward(first, stop, cache)
            _, _, reused = consumer(x, rope, mask, past_key_values=cache, position_ids=position, prev_topk_indices=selected)
            if reused is not selected or any(cache.get_seq_length(layer) != stop for layer in LAYERS):
                raise ValueError("Native IndexShare or original chronological K/V accumulation changed")
            if stop % 512 == 0 or stop == TOTAL - 1:
                progress("provider_computed_prefix", original_positions=stop, elapsed_seconds=monotonic() - started)

        dense_cache = deepcopy(cache)
        x, position, rope, mask, selected = owner_forward(TOTAL - 1, TOTAL, cache)
        natural, probs, reused = consumer(x, rope, mask, past_key_values=cache, position_ids=position,
                                           prev_topk_indices=selected)
        full = torch.arange(TOTAL, dtype=selected.dtype).reshape(1, 1, TOTAL)
        dense, dense_probs, dense_used = consumer(x, rope, mask, past_key_values=dense_cache, position_ids=position,
                                                  prev_topk_indices=full)
        if (reused is not selected or dense_used is not full or selected.shape != (1, 1, 2048)
                or any(cache.get_seq_length(layer) != TOTAL for layer in LAYERS)
                or dense_cache.get_seq_length(3) != TOTAL):
            raise ValueError("The native final query did not access the full chronological key range")
        selected_ids = selected.flatten().tolist()
        omitted = sorted(set(range(TOTAL)) - set(selected_ids))
        if len(set(selected_ids)) != 2048 or any(not 0 <= i < TOTAL for i in selected_ids) or len(omitted) != 3:
            raise ValueError("Natural top-k did not exclude exactly the three smallest-ranked keys")
        if probs.shape != (1, cfg.num_attention_heads, 1, TOTAL) or dense_probs.shape != probs.shape:
            raise ValueError("The last native attention row has a different extent")
        if (not torch.isfinite(natural).all() or not torch.isfinite(dense).all() or torch.count_nonzero(probs[..., omitted])
                or (dense_probs[..., omitted] <= 0).any()):
            raise ValueError("Natural pruning did not causally zero the omitted keys against the same dense input")
        difference = (natural.float() - dense.float()).abs().max().item()
        if difference <= 0:
            raise ValueError("Natural pruning did not measurably affect the original shared output")
    return {"owner": 2, "consumer": 3, "actual_context": TOTAL, "natural_topk": 2048,
            "native_prefill_chunk": CHUNK, "natural_omitted": omitted,
            "selected_indices_sha256": sha256(json.dumps(selected_ids, separators=(",", ":")).encode()).hexdigest(),
            "consumer_exact_owner_index_tensor": True, "natural_omitted_probabilities_all_zero": True,
            "matched_dense_omitted_probability_min": dense_probs[..., omitted].min().item(),
            "matched_dense_output_max_abs_delta": difference, "actual_original_weights_bytes_by_layer": bytes_by_layer,
            "elapsed_seconds": monotonic() - started, "cpu_process_hwm_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "controlled_hidden_input": True, "cpu_only": True, "optimizer_updates": 0, "whole_model_updates": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    if any(os.environ.get(key) != "" for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")):
        raise ValueError("Disable device visibility in the CPU validation environment")
    cfg, sources = read_attention_shards(args.metadata, args.archive)
    print(json.dumps(exercise(cfg, sources), sort_keys=True))
