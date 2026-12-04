"""Numerical expert-parallel reference for the original GLM-5.3 router."""

from collections.abc import Callable

import torch
from torch import distributed as dist


class Exchange(torch.autograd.Function):
    """Autograd-aware, variable-rank all-to-all with the inverse in backward."""

    @staticmethod
    def forward(ctx, values, sent, received, group):
        ctx.sent = sent
        ctx.received = received
        ctx.group = group
        outgoing = values.contiguous()
        incoming = values.new_empty((sum(received), *values.shape[1:]))
        dist.all_to_all_single(incoming, outgoing, output_split_sizes=list(received),
                               input_split_sizes=list(sent), group=group)
        return incoming

    @staticmethod
    def backward(ctx, gradient):
        returning = gradient.new_empty((sum(ctx.sent), *gradient.shape[1:]))
        dist.all_to_all_single(returning, gradient.contiguous(), output_split_sizes=list(ctx.sent),
                               input_split_sizes=list(ctx.received), group=ctx.group)
        return returning, None, None, None


def local_expert_parallel(hidden: torch.Tensor, expert_ids: torch.Tensor, weights: torch.Tensor,
                          total_experts: int, group, evaluate: Callable) -> torch.Tensor:
    """Evaluate the current rank's owned experts after stable contiguous routing."""
    if not dist.is_initialized():
        raise ValueError("An explicit initialized expert-parallel process group is required")
    size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    n_experts, extra = divmod(total_experts, size)
    if (hidden.ndim != 2 or expert_ids.ndim != 2 or expert_ids.shape != weights.shape
            or expert_ids.shape[0] != hidden.shape[0] or not expert_ids.shape[1]
            or expert_ids.dtype != torch.int64 or extra or not n_experts
            or expert_ids.device != hidden.device or weights.device != hidden.device):
        raise ValueError("Unexpected exact router tensor layout or expert partition")
    if expert_ids.numel() and (int(expert_ids.min()) < 0 or int(expert_ids.max()) >= total_experts):
        raise ValueError("A selected expert is outside the exact checkpoint inventory")
    if not torch.isfinite(weights).all() or not weights.is_floating_point():
        raise ValueError("The original router supplied invalid expert weights")
    top_k = expert_ids.shape[1]
    flat = expert_ids.flatten()
    owners = flat // n_experts
    permutation = torch.argsort(owners, stable=True)
    outgoing = torch.bincount(owners, minlength=size)
    incoming = torch.empty_like(outgoing)
    dist.all_to_all_single(incoming, outgoing, group=group)
    sent, received = tuple(outgoing.tolist()), tuple(incoming.tolist())

    routed = hidden.index_select(0, permutation // top_k)
    ids = flat.index_select(0, permutation)
    local_ids = torch.empty(sum(received), device=ids.device, dtype=ids.dtype)
    dist.all_to_all_single(local_ids, ids, input_split_sizes=list(sent), output_split_sizes=list(received), group=group)
    local_ids = local_ids - rank * n_experts
    if local_ids.numel() and (int(local_ids.min()) < 0 or int(local_ids.max()) >= n_experts):
        raise ValueError("A received route does not belong to a local original expert")
    incoming_hidden = Exchange.apply(routed, sent, received, group)
    expert_results = evaluate(incoming_hidden, local_ids)
    if (expert_results.shape != incoming_hidden.shape or expert_results.dtype != hidden.dtype
            or expert_results.device != hidden.device):
        raise ValueError("The local expert kernel changed output dtype, shape or device")
    if incoming_hidden.requires_grad and not expert_results.requires_grad:
        if expert_results.numel():
            raise ValueError("The local expert detached an active route from autograd")
        expert_results = expert_results + incoming_hidden
    computed = Exchange.apply(expert_results, received, sent, group)
    restored = torch.empty_like(computed).index_copy(0, permutation, computed)
    weighted = (restored.reshape(*weights.shape, hidden.shape[1]).float()*weights.float().unsqueeze(-1)).sum(dim=1)
    return weighted.to(hidden.dtype)
