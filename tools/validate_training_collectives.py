"""Validate the shared BF16 communication path before distributed model loading."""

from argparse import ArgumentParser
from datetime import timedelta
import json
import os
from pathlib import Path
import socket


def run(output, expected_nodes, local_world_size):
    import torch
    import torch.distributed as dist

    if not torch.version.hip or not torch.cuda.is_available() or not dist.is_nccl_available():
        raise RuntimeError(
            f"RCCL on visible HIP devices is required: "
            f"hip={torch.version.hip}, visible={torch.cuda.device_count()}, nccl={dist.is_nccl_available()}"
        )
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != expected_nodes * local_world_size or torch.cuda.device_count() != local_world_size:
        raise ValueError("Torch world or visible device count differs from the requested layout")
    if not os.environ.get("SLURM_STEP_ID", "").isdecimal():
        raise ValueError("An actual numbered Slurm step is required")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=120))
    try:
        info = [None] * world
        dist.all_gather_object(info, (socket.gethostname(), local_rank, torch.cuda.get_device_name(device)))
        hosts = {node for node, _, _ in info}
        if (len(hosts) != expected_nodes or
                any(sorted(index for node, index, _ in info if node == host) != list(range(local_world_size))
                    for host in hosts)):
            raise ValueError("Native rank placement is inconsistent")

        def check_group(members, group):
            group_rank = members.index(rank)
            count = len(members)
            reduced = torch.tensor([rank % 5 + 1], dtype=torch.bfloat16, device=device)
            dist.all_reduce(reduced, group=group)
            if reduced.item() != sum(member % 5 + 1 for member in members):
                raise RuntimeError("BF16 all-reduce value differs from the reference")

            class Exchange(torch.autograd.Function):
                @staticmethod
                def forward(ctx, value):
                    received = torch.empty_like(value)
                    dist.all_to_all_single(received, value, group=group)
                    return received

                @staticmethod
                def backward(ctx, grad):
                    returned = torch.empty_like(grad)
                    dist.all_to_all_single(returned, grad.contiguous(), group=group)
                    return returned

            width = 8
            def tokens(source, target):
                return [(source * 7 + target * 3 + offset) % 23 + 1 for offset in range(width)]

            sent = torch.tensor(
                [tokens(group_rank, dst) for dst in range(count)],
                dtype=torch.bfloat16, device=device, requires_grad=True,
            )
            received = Exchange.apply(sent)
            expect = torch.tensor(
                [tokens(src, group_rank) for src in range(count)],
                dtype=torch.bfloat16, device=device,
            )
            if not torch.equal(received, expect):
                raise RuntimeError("BF16 all-to-all exchanged an unexpected token or rank")
            loss = received.float().sum() * (group_rank % 3 + 2)
            loss.backward()
            grad = torch.tensor(
                [[dst % 3 + 2] * width for dst in range(count)],
                dtype=torch.bfloat16, device=device,
            )
            if not torch.equal(sent.grad, grad):
                raise RuntimeError("BF16 all-to-all backward routed a gradient to the wrong rank")

        check_group(list(range(world)), dist.group.WORLD)
        for host in sorted(hosts):
            members = [i for i, (node, _, _) in enumerate(info) if node == host]
            group = dist.new_group(members, timeout=timedelta(seconds=120))
            if rank in members:
                check_group(members, group)
        torch.cuda.synchronize(device)
        dist.barrier(device_ids=[local_rank])
        if rank == 0:
            receipt = {
                "slurm_step": f"{os.environ['SLURM_JOB_ID']}.{os.environ['SLURM_STEP_ID']}",
                "nodes": sorted(hosts), "world_size": world, "ranks": info,
                "torch": torch.__version__, "hip": torch.version.hip,
                "bf16": ["all_reduce", "all_to_all", "all_to_all_backward"],
                "scopes": ["within_node", "across_nodes"], "model_weights": False,
            }
            with output.open("x", encoding="utf-8") as stream:
                json.dump(receipt, stream, indent=2, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
    finally:
        dist.destroy_process_group()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--devices-per-node", type=int, default=8)
    args = parser.parse_args()
    if not 2 <= args.nodes <= 8 or not 2 <= args.devices_per_node <= 8:
        parser.error("choose 2–8 nodes and 2–8 devices per node")
    if args.nodes * args.devices_per_node > 32:
        parser.error("this bounded exact BF16 validation supports at most 32 ranks")
    run(args.output, args.nodes, args.devices_per_node)


if __name__ == "__main__":
    main()
