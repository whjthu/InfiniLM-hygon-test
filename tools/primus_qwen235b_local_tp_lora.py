"""Attention-only LoRA for Megatron's local TP linears without Transformer Engine."""

import torch
from torch import nn
from torch.nn import functional as F

from megatron.core import parallel_state
from megatron.core.tensor_parallel.layers import (
    ColumnParallelLinear,
    RowParallelLinear,
    set_tensor_model_parallel_attributes,
)
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
    reduce_from_tensor_model_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint


class LocalAttentionLoRA(nn.Module):
    def __init__(self, linear, *, rank: int, alpha: float, seed: int):
        super().__init__()
        if not isinstance(linear, (ColumnParallelLinear, RowParallelLinear)):
            raise TypeError("Expected one pinned Megatron local tensor-parallel linear")
        if rank <= 0 or alpha <= 0 or linear.weight.is_meta:
            raise ValueError("Requires positive LoRA rank/alpha and an allocated local weight")
        column = isinstance(linear, ColumnParallelLinear)
        if column and (linear.gather_output or linear.disable_grad_reduce):
            raise ValueError("Column LoRA requires local outputs and normal tensor-parallel gradients")
        if not column and not linear.input_is_parallel:
            raise ValueError("Row LoRA requires an already partitioned input")
        self.base = linear
        self.column = column
        self.sequence_parallel = linear.sequence_parallel
        self.scale = alpha / rank
        self.tp_group = linear.tp_group
        self.base.requires_grad_(False)
        o_local, i_local = linear.weight.shape
        # Create one small full CPU A so TP=1 and TP>1 start with the same logical adapter.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        full_a = torch.empty(rank, linear.input_size, dtype=torch.float32)
        nn.init.normal_(full_a, mean=0.0, std=0.02, generator=generator)
        if not column:
            tp_rank = torch.distributed.get_rank(group=self.tp_group)
            full_a = full_a[:, tp_rank * i_local:(tp_rank + 1) * i_local]
        self.lora_a = nn.Parameter(full_a.to(device=linear.weight.device, dtype=linear.weight.dtype).contiguous())
        self.lora_b = nn.Parameter(linear.weight.new_zeros(o_local, rank))
        set_tensor_model_parallel_attributes(self.lora_a, not column, 1 if not column else -1, 1)
        set_tensor_model_parallel_attributes(self.lora_b, column, 0 if column else -1, 1)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, input_, weight=None, runtime_gather_output=None):
        if weight is not None or runtime_gather_output:
            raise ValueError("This LoRA wrapper requires its own base weight and partition-local output")
        output, bias = self.base(input_)
        a, b = self.lora_a, self.lora_b
        if self.column and self.sequence_parallel:
            # The shared A sees a different subset of sequence positions on each rank.
            a = copy_to_tensor_model_parallel_region(a, self.tp_group)
            hidden = gather_from_sequence_parallel_region(F.linear(input_, a), group=self.tp_group)
        elif self.sequence_parallel:
            hidden = reduce_scatter_to_sequence_parallel_region(F.linear(input_, a), group=self.tp_group)
            b = copy_to_tensor_model_parallel_region(b, self.tp_group)
        elif self.column:
            # Complete the gradient of the shared A after the output-sharded B.
            hidden = copy_to_tensor_model_parallel_region(F.linear(input_, a), self.tp_group)
        else:
            # Combine contributions from all input shards before the replicated B.
            hidden = reduce_from_tensor_model_parallel_region(F.linear(input_, a), self.tp_group)
        return output + F.linear(hidden, b) * self.scale, bias

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        metadata = dict(metadata or {})
        if "dp_cp_group" not in metadata:
            metadata["dp_cp_group"] = parallel_state.get_data_parallel_group(with_context_parallel=True)
        base = self.base.sharded_state_dict(prefix + "base.", sharded_offsets, metadata)
        axes = {"lora_b": 0} if self.column else {"lora_a": 1}
        adapters = make_sharded_tensors_for_checkpoint(
            {"lora_a": self.lora_a, "lora_b": self.lora_b}, prefix,
            tensor_parallel_layers_axis_map=axes, sharded_offsets=sharded_offsets,
            tp_group=self.tp_group, dp_cp_group=metadata["dp_cp_group"],
        )
        return {**base, **adapters}


def wrap_qwen_attentions(model, *, global_layer_start: int, rank: int, alpha: float, seed: int) -> tuple[str, ...]:
    """Freeze the already loaded base and attach one QKV and one output adapter per local layer."""
    model.requires_grad_(False)
    expected = []
    for i, layer in enumerate(model.decoder.layers):
        for offset, target in enumerate(("linear_qkv", "linear_proj")):
            attention = layer.self_attention
            original = getattr(attention, target)
            wrapper = LocalAttentionLoRA(original, rank=rank, alpha=alpha, seed=seed + 2 * (global_layer_start + i) + offset)
            setattr(attention, target, wrapper)
            expected.extend(f"decoder.layers.{i}.self_attention.{target}.{name}" for name in ("lora_a", "lora_b"))
    actual = {name for name, value in model.named_parameters() if value.requires_grad}
    if not expected or actual != set(expected):
        raise ValueError("The trainable parameters do not match the attention-only LoRA contract")
    return tuple(expected)
