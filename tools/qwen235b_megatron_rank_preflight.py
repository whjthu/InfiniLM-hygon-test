"""Check native group membership and RCCL before each original Qwen partition is opened."""

from collections import Counter
import os
import socket


def validate_placement(placements, tp_groups, expected_cards_per_node):
    by_host = Counter(host for host, _ in placements)
    if not by_host or set(by_host.values()) != {expected_cards_per_node}:
        raise ValueError(f"Expected exactly {expected_cards_per_node} native workers on each node")
    if len(set(placements)) != len(placements):
        raise ValueError("Two distributed ranks selected the same local device")
    for group in tp_groups:
        if len({placements[rank][0] for rank in group}) != 1:
            raise ValueError("A tensor-parallel group spans nodes")


def verify_live_groups(*, tp: int, pp: int, ep: int, ranks_per_node: int) -> dict:
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.cuda.current_device()
    if not torch.version.hip or torch.version.cuda or torch.cuda.device_count() != ranks_per_node or device != local_rank:
        raise ValueError("The worker does not select its one Slurm-visible Hygon device")
    world = dist.get_world_size()
    rank = dist.get_rank()
    pg = parallel_state.get_tensor_model_parallel_group()
    pipeline = parallel_state.get_pipeline_model_parallel_group()
    experts = parallel_state.get_expert_model_parallel_group()
    groups = {k: dist.get_process_group_ranks(g) for k, g in (
        ("tensor", pg), ("pipeline", pipeline), ("expert", experts),
    )}
    if {key: len(group) for key, group in groups.items()} != {"tensor": tp, "pipeline": pp, "expert": ep}:
        raise ValueError("Live Megatron communication groups differ from the frozen plan")
    all_placements = [None] * world
    dist.all_gather_object(all_placements, (socket.gethostname(), device, groups["tensor"]))
    validate_placement([(host, slot) for host, slot, _ in all_placements],
                       [group for _, _, group in all_placements], ranks_per_node)
    for pg_, peers in ((pg, groups["tensor"]), (pipeline, groups["pipeline"])):
        value = torch.tensor(rank, dtype=torch.int64, device=device)
        dist.all_reduce(value, group=pg_)
        if value.item() != sum(peers):
            raise RuntimeError("Native tensor or pipeline RCCL peer roster was not exercised correctly")
    src = torch.arange(ep, dtype=torch.int64, device=device) * (world + 1) + rank
    out = torch.empty_like(src)
    dist.all_to_all_single(out, src, group=experts)
    index = groups["expert"].index(rank)
    if out.tolist() != [index * (world + 1) + peer for peer in groups["expert"]]:
        raise RuntimeError("Native expert-parallel RCCL all-to-all returned the wrong source order")
    return {"host": socket.gethostname(), "device": device, "groups": groups, "world": world,
            "pipeline_spans_hosts": len({all_placements[peer][0] for peer in groups["pipeline"]}) > 1,
            "hip": torch.version.hip, "backend": str(dist.get_backend()), "rank": rank}
