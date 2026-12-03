"""Qualify one directly loaded original Qwen3-235B layer through native local Megatron."""

from argparse import ArgumentParser
from datetime import timedelta
import json
from math import prod
import os
from pathlib import Path
from time import monotonic
import typing

from check_qwen235b_lora_preflight import inspect_identity
from primus_qwen235b_hf_partition import rank_plan, copy_rank_weights


MODEL = "Qwen3-235B-A22B-Instruct-2507"
CONFIG_SHA = "ad59a339665ee1c68cbff06ac72c9e59f5183ebfaf3698c98737e003a870e9e2"
INDEX_SHA = "821d06bca7fdd15b787dfd5ac169815ecaf0fa0b6952e143fff472df26072f03"
LAYERS, ORIGINAL_LAYER, WIDTH, SEQUENCE, DEVICES = 94, 2, 4096, 512, 4
MIN_FREE = 16 << 30


def layer_copies(tp_rank, ep_rank):
    # PP=94 is used only to select a single layer from the existing checkpoint mapper.
    copies, targets = rank_plan(pp=LAYERS, pp_rank=ORIGINAL_LAYER, tp=DEVICES, tp_rank=tp_rank,
                                ep=DEVICES, ep_rank=ep_rank, padded_vocab=152064)
    if any(not item.target.startswith("decoder.layers.0.") for item in copies):
        raise ValueError("A weight other than the exact original decoder layer entered the component")
    return copies, targets


def logical_bytes(item):
    extents = [len(range(*item.source_index[i].indices(d))) if i < len(item.source_index) else d
               for i, d in enumerate(item.shape)]
    return prod(extents) * 2


def structural_scope(checkpoint, mapping):
    all_sources = set()
    rank_bytes = []
    artifacts = set()
    for tp in range(DEVICES):
        copies, targets = layer_copies(tp, tp)
        names = {item.source for item in copies}
        if not names <= mapping.keys() or len(copies) != 105 or len(targets) != 71:
            raise ValueError("The selected layer no longer maps the original attention, router and 32 expert modules per rank")
        all_sources.update(names)
        rank_bytes.append(sum(map(logical_bytes, copies)))
        artifacts.update(mapping[name] for name in names)
    if len(all_sources) != 393 or not all((checkpoint / name).is_file() for name in artifacts):
        raise ValueError("The original layer's full 128-expert tensor map is not present")
    return {"original_layer_zero_based": ORIGINAL_LAYER, "original_unique_tensors": len(all_sources),
            "logical_copy_bytes_by_rank": rank_bytes, "distinct_original_shards": sorted(artifacts),
            "planned_unique_gpus": DEVICES, "weight_payload_bytes_read_during_preflight": 0}


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def local_configuration():
    if not hasattr(typing, "override"):
        from typing_extensions import override
        typing.override = override
    import torch
    from torch import nn
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.transformer.enums import AttnBackend
    from megatron.core.transformer.transformer_config import TransformerConfig

    cfg = TransformerConfig(
        num_layers=1, hidden_size=WIDTH, num_attention_heads=64, num_query_groups=4, kv_channels=128,
        ffn_hidden_size=12288, num_moe_experts=128, moe_ffn_hidden_size=1536, moe_router_topk=8,
        moe_token_dispatcher_type="alltoall", moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0, moe_grouped_gemm=False, qk_layernorm=True, qk_l2_norm=False,
        tensor_model_parallel_size=DEVICES, pipeline_model_parallel_size=1, expert_model_parallel_size=DEVICES,
        expert_tensor_parallel_size=1, context_parallel_size=1, sequence_parallel=True,
        normalization="RMSNorm", layernorm_epsilon=1e-6, persist_layer_norm=False, hidden_dropout=0.0,
        attention_dropout=0.0, attention_backend=AttnBackend.unfused, transformer_impl="local",
        gated_linear_unit=True, activation_func=nn.functional.silu, add_bias_linear=False,
        add_qkv_bias=False, bf16=True, params_dtype=torch.bfloat16, apply_rope_fusion=False,
        masked_softmax_fusion=False, bias_dropout_fusion=False, gradient_accumulation_fusion=False,
    )
    spec = get_gpt_layer_local_spec(num_experts=128, moe_grouped_gemm=False, qk_layernorm=True, normalization="RMSNorm")
    return cfg, spec


def native_trial(checkpoint, mapping, output, scope):
    cfg, spec = local_configuration()
    import torch
    from torch import nn
    import torch.distributed as dist
    from megatron.core import parallel_state
    from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.spec_utils import build_module
    from primus_qwen235b_local_tp_lora import LocalAttentionLoRA
    from qwen235b_megatron_rank_preflight import verify_live_groups

    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    if (torch.version.hip != "6.3.26113" or torch.version.cuda or torch.cuda.device_count() != DEVICES
            or os.environ["WORLD_SIZE"] != str(DEVICES) or torch.__version__.split("+")[0] != "2.10.0"):
        raise ValueError("Expected the actual fixed DTK ROCm environment and four same-node devices")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()

    def memory():
        free, total = torch.cuda.mem_get_info(device)
        if free < MIN_FREE:
            raise ValueError("The actual local device crossed the 16 GiB free-memory floor")
        return {"free": free, "total": total, "peak_allocated": torch.cuda.max_memory_allocated(device),
                "peak_reserved": torch.cuda.max_memory_reserved(device)}

    def phase(name, **evidence):
        write(output / f"rank-{rank:02d}-{name}.json", {"rank": rank, "wall_seconds": monotonic() - start, **evidence})

    phase("start", memory=memory())
    dist.init_process_group("nccl", timeout=timedelta(minutes=4), device_id=device)
    try:
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=DEVICES, pipeline_model_parallel_size=1,
                                                 context_parallel_size=1, expert_model_parallel_size=DEVICES,
                                                 expert_tensor_parallel_size=1, distributed_timeout_minutes=4)
        model_parallel_cuda_manual_seed(2352507)
        topology = verify_live_groups(tp=DEVICES, pp=1, ep=DEVICES, ranks_per_node=DEVICES)
        if topology["pipeline_spans_hosts"] or topology["world"] != DEVICES:
            raise ValueError("A same-node component unexpectedly spanned hosts or skipped a device")
        phase("collectives", native=topology, memory=memory())

        groups = ProcessGroupCollection.use_mpu_process_groups()
        layer = build_module(spec, config=cfg, layer_number=ORIGINAL_LAYER + 1, pg_collection=groups, add_layer_offset=False)
        names = {"decoder.layers.0." + key: value for key, value in layer.named_parameters()}
        types = {key: str(value.dtype) for key, value in names.items()}
        phase("constructed", memory=memory(), actual_dtypes=types)
        copies, targets = layer_copies(parallel_state.get_tensor_model_parallel_rank(),
                                      parallel_state.get_expert_model_parallel_rank())
        if set(names) != set(targets):
            raise ValueError(f"Native parameter map differs; missing={sorted(set(targets) - names.keys())[:8]}, "
                             f"extra={sorted(names.keys() - set(targets))[:8]}")
        loaded = copy_rank_weights(names, checkpoint, mapping, copies, targets)
        layer.to(device=device)
        torch.cuda.synchronize()
        if loaded["copied_tensor_bytes"] != sum(map(logical_bytes, copies)):
            raise ValueError("The native loader did not consume all declared original slices")
        phase("loaded", memory=memory(), **loaded)
        norm = layer.input_layernorm
        if (type(norm) is not nn.RMSNorm or norm.weight.dtype != torch.bfloat16
                or not norm.weight.sequence_parallel):
            raise ValueError("The actual generated layer did not select the qualified local SP RMSNorm")

        layer.train().requires_grad_(False)
        rotary = RotaryEmbedding(kv_channels=128, rotary_percent=1.0, rotary_base=5000000, cp_group=groups.cp)
        positions = rotary(SEQUENCE)
        expected = torch.arange(SEQUENCE, dtype=torch.float32, device=device) * (5000000.0 ** (-126 / 128))
        if tuple(positions.shape) != (SEQUENCE, 1, 1, 128):
            raise ValueError("The real local RoPE shape differs")
        torch.testing.assert_close(positions[:, 0, 0, 63], expected, atol=1e-6, rtol=2e-6)
        full_hidden = torch.randn((SEQUENCE, 1, WIDTH), generator=torch.Generator().manual_seed(2352002)).mul_(0.125)
        hidden = full_hidden.chunk(DEVICES)[rank].to(device=device, dtype=torch.bfloat16).requires_grad_(True)
        mask = torch.ones((1, 1, SEQUENCE, SEQUENCE), dtype=torch.bool, device=device).triu_(1)
        routed = []

        def routed_tokens(_module, _inputs, outputs):
            probabilities, routing_map = outputs
            if probabilities.shape != routing_map.shape or routing_map.dtype != torch.bool or routing_map.shape[-1] != 128:
                raise ValueError("The original router did not produce the native top-k expert assignment map")
            if not torch.isfinite(probabilities).all() or not torch.all(routing_map.sum(-1) == 8):
                raise ValueError("The original MoE did not route every local token to eight finite experts")
            routed.append({"tokens": routing_map.numel() // 128,
                           "distinct_experts": int(routing_map.reshape(-1, 128).any(0).count_nonzero().item())})

        def forward():
            result, _ = layer(hidden, attention_mask=mask, rotary_pos_emb=positions)
            if result.shape != hidden.shape or not torch.isfinite(result).all():
                raise ValueError("Non-finite or incorrectly shaped output from the original local layer")
            return result

        hook = layer.mlp.router.register_forward_hook(routed_tokens)
        try:
            with torch.no_grad():
                control = forward()
            base = [(value, value._version) for value in layer.parameters()]
            adapters = []
            for offset, key in enumerate(("linear_qkv", "linear_proj")):
                module = LocalAttentionLoRA(getattr(layer.self_attention, key), rank=8, alpha=16, seed=2352511 + offset)
                setattr(layer.self_attention, key, module)
                adapters.append(module)
            actual = forward()
            torch.testing.assert_close(actual, control, rtol=0, atol=0)
            loss = actual.float().square().mean()
            loss.backward()
            if hidden.grad is None or not torch.isfinite(hidden.grad).all() or not hidden.grad.count_nonzero():
                raise ValueError("The original layer did not produce a finite nonzero activation gradient")
            if any(w.lora_b.grad is None or not torch.isfinite(w.lora_b.grad).all()
                   or not w.lora_b.grad.count_nonzero() for w in adapters):
                raise ValueError("An original local attention projection did not carry the adapter gradient")
            optimizer = torch.optim.AdamW([p for p in layer.parameters() if p.requires_grad], lr=5e-5,
                                          weight_decay=0.01)
            optimizer.step()
            if not all(torch.isfinite(w.lora_b).all() and w.lora_b.count_nonzero() for w in adapters):
                raise ValueError("The isolated layer failed to update both adapters")
            if any(p.requires_grad or p.grad is not None or p._version != version for p, version in base):
                raise ValueError("A frozen original parameter was modified")
            if len(routed) != 2 or routed[0] != routed[1] or not routed[0]["tokens"]:
                raise ValueError("The original MoE did not produce the same controlled routing in both forwards")
            torch.cuda.synchronize()
            phase("update", memory=memory(), loss=loss.item(), routing=routed,
                  controlled_sequence_length=SEQUENCE, original_layer_zero_based=scope["original_layer_zero_based"],
                  zero_adapter_identity=True, original_weight_gradients=False, local_adapter_updates=1,
                  whole_model_optimizer_updates=0)
        finally:
            hook.remove()
    finally:
        if parallel_state.model_parallel_is_initialized():
            parallel_state.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--rank-output", type=Path)
    parser.add_argument("--config-only", action="store_true")
    args = parser.parse_args()
    if args.checkpoint.name != MODEL:
        raise ValueError("The experiment requires the original Instruct-2507 checkpoint")
    _, _, original = inspect_identity(args.checkpoint, CONFIG_SHA, INDEX_SHA)
    scope = structural_scope(args.checkpoint, original["weight_map"])
    if args.config_only:
        if args.rank_output is not None:
            raise ValueError("Configuration-only does not create accelerator rank telemetry")
        config, spec = local_configuration()
        norm = spec.submodules.input_layernorm(config, WIDTH, eps=1e-6)
        import torch

        if not isinstance(norm, torch.nn.RMSNorm) or not norm.weight.sequence_parallel or norm.weight.dtype != torch.bfloat16:
            raise ValueError("The selected native local layer spec did not choose the qualified model-width RMSNorm")
        print(json.dumps({**scope, "spec": spec.module.__name__, "qualified_norm": type(norm).__name__,
                          "native_torch_version": torch.__version__, "native_hip_version": torch.version.hip,
                          "visible_dcu": torch.cuda.device_count(), "complete_layer_constructed": False}))
    elif args.rank_output is None:
        print(json.dumps(scope, sort_keys=True))
    else:
        native_trial(args.checkpoint, original["weight_map"], args.rank_output, scope)
