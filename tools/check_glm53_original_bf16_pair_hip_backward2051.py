"""Exercise native GLM-5.3 natural pruning and frozen two-layer LoRA backward on a DCU."""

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
    import torch
    from torch import nn
    from safetensors import safe_open
    import transformers
    from transformers.cache_utils import DynamicCache
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaAttention, GlmMoeDsaRotaryEmbedding

    if (transformers.__version__ != "5.15.0" or torch.cuda.device_count() != 1
            or torch.version.hip != "6.3.26113" or torch.version.cuda):
        raise ValueError("Require the original Transformers 5.15.0 and one native Hygon DCU")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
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
        module.requires_grad_(False).to(device).eval()
        bytes_by_layer[layer] = sum(t.numel() * t.element_size() for t in values.values())
        progress("layer_materialized", layer=layer, bytes=bytes_by_layer[layer])

    generator = torch.Generator(device="cpu").manual_seed(5302051)
    hidden = torch.randn((1, TOTAL, cfg.hidden_size), generator=generator).mul_(0.125).bfloat16().to(device)
    rotary = GlmMoeDsaRotaryEmbedding(cfg).to(device)
    cache = DynamicCache(config=cfg)

    def context(first, stop):
        position = torch.arange(first, stop, device=device).reshape(1, -1)
        x = hidden[:, first:stop]
        causal = torch.zeros((1, 1, stop - first, stop), dtype=torch.float32, device=device)
        causal.masked_fill_(torch.arange(stop, device=device)[None, :] > position.T, float("-inf"))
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

        prefix_cache = deepcopy(cache)
        dense_cache = deepcopy(cache)
        x, position, rope, mask, selected = owner_forward(TOTAL - 1, TOTAL, cache)
        natural, probs, reused = consumer(x, rope, mask, past_key_values=cache, position_ids=position,
                                           prev_topk_indices=selected)
        full = torch.arange(TOTAL, dtype=selected.dtype, device=device).reshape(1, 1, TOTAL)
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
    class Adapter(nn.Module):
        """LoRA uses FP32 trainables over the original frozen projection."""
        def __init__(self, linear):
            super().__init__()
            self.linear = linear
            self.a = nn.Parameter(torch.randn((8, linear.in_features), generator=generator).mul_(0.01).to(device))
            self.b = nn.Parameter(torch.zeros((linear.out_features, 8), device=device))

        def forward(self, value):
            lora = torch.nn.functional.linear(torch.nn.functional.linear(value.float(), self.a), self.b)
            return self.linear(value) + (2*lora).to(value.dtype)

    frozen = [(p,p._version) for block in (owner,consumer) for p in block.parameters()]
    adapters = []
    for block in (owner,consumer):
        for name in ("q_b_proj","o_proj"):
            component = Adapter(getattr(block,name))
            setattr(block,name,component)
            adapters.append(component)
    params = [p for adapter in adapters for p in (adapter.a,adapter.b)]
    optimizer = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.01)

    def final_query():
        candidate = deepcopy(prefix_cache)
        q, q_pos, q_rope, q_mask, ids = owner_forward(TOTAL-1,TOTAL,candidate)
        out, probability, repeated = consumer(q,q_rope,q_mask,past_key_values=candidate,position_ids=q_pos,
                                              prev_topk_indices=ids)
        if (repeated is not ids or ids.shape != (1,1,2048)
                or any(candidate.get_seq_length(i)!=TOTAL for i in LAYERS)
                or torch.count_nonzero(probability[...,omitted])):
            raise ValueError("The original gradient path did not use the same naturally pruned owner tensor")
        return out, ids

    value, used = final_query()
    if not torch.equal(value, natural) or not torch.equal(used, selected):
        raise ValueError("Zero-initialized LoRA unexpectedly changed the original native final output")
    loss = value.float().square().mean()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite final-query objective")
    loss.backward()
    gradients = []
    for adapter in adapters:
        if adapter.b.grad is None or not torch.isfinite(adapter.b.grad).all() or not adapter.b.grad.count_nonzero():
            raise ValueError("Every original q_b/o projection must have a finite nonzero LoRA B gradient")
        gradients.append(adapter.b.grad.float().norm().item())
    norm = torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
    optimizer.step()
    del value, used
    with torch.no_grad():
        trained, _ = final_query()
        output_delta = (trained.float()-natural.float()).abs().max().item()
    if (len(optimizer.state)!=8 or any(float(row["step"])!=1 for row in optimizer.state.values())
            or any(not adapter.b.count_nonzero() for adapter in adapters)
            or any(p.requires_grad or p.grad is not None or p._version!=version for p,version in frozen)):
        raise ValueError("Did not witness one real frozen-base adapter optimizer update across the original two layers")
    return {"owner":2,"consumer":3,"context":TOTAL,"cache_prefix":TOTAL-1,"natural_topk":2048,
            "original_attention_tensors":19,"original_weights_bytes_by_layer":bytes_by_layer,
            "real_natural_omissions":len(omitted),"dense_control_maxabs_output_delta":difference,
            "gradients":gradients,"pre_clip_gradient_norm":float(norm),"loss":loss.item(),
            "post_update_last_token_delta":output_delta,"component_optimizer_updates":1,"full_model_updates":0,
            "backend":"Transformers eager BF16 on HIP","prefix_detached":True,"mtp_loaded":False,
            "peak_dcu_allocated_bytes":torch.cuda.max_memory_allocated(device),
            "peak_dcu_reserved_bytes":torch.cuda.max_memory_reserved(device),
            "elapsed_seconds":monotonic()-started}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    if not os.environ.get("SLURM_STEP_ID", "").isdecimal():
        raise ValueError("Run within the exact numbered one-DCU native step")
    cfg, sources = read_attention_shards(args.metadata, args.archive)
    print(json.dumps(exercise(cfg, sources), sort_keys=True))
