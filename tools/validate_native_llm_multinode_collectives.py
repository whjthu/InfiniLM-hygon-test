"""Run an actual multi-node RCCL gate without loading model weights."""

from argparse import ArgumentParser
from datetime import timedelta
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from time import monotonic


def write_witness(out, rank, phase, **fields):
    with (out / f"rank-{rank:02d}.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"rank": rank, "phase": phase, **fields}, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()


def worker(out, expected):
    from torch import distributed as dist
    import torch

    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != expected or torch.cuda.device_count() != 8 or not torch.version.hip:
        raise ValueError("The real rank count, eight local devices or HIP runtime changed")
    torch.cuda.set_device(local)
    node = os.environ["SLURMD_NODENAME"]
    write_witness(out, rank, "torch_loaded", node=node, local_rank=local, world=world,
                  dcu_count=torch.cuda.device_count(), torch_version=torch.__version__)
    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=95))
    write_witness(out, rank, "process_group_created", backend=dist.get_backend())
    start = monotonic()
    dist.barrier(device_ids=[local])
    torch.cuda.synchronize()
    write_witness(out, rank, "default_barrier_passed", seconds=monotonic() - start)

    device = torch.device("cuda", local)
    ordinal = torch.tensor(rank + 1, dtype=torch.int64, device=device)
    dist.all_reduce(ordinal)
    if ordinal.item() != world * (world + 1) // 2:
        raise RuntimeError("Ranks did not contribute exactly once")
    values = torch.full((8_388_608,), rank % 4 + 1, dtype=torch.bfloat16, device=device)
    timing = []
    for _ in range(3):
        values.fill_(rank % 4 + 1)
        torch.cuda.synchronize()
        start = monotonic()
        dist.all_reduce(values)
        torch.cuda.synchronize()
        timing.append(monotonic() - start)
        if not torch.all(values == world * 5 / 2).item():
            raise RuntimeError("BF16 default-group reduction gave an incorrect result")
    write_witness(out, rank, "allreduce_verified", ordinal_sum=ordinal.item(),
                  bf16_result=float(values[0].item()), payload_bytes=values.numel() * values.element_size(),
                  seconds=timing, backend=dist.get_backend())
    dist.destroy_process_group()


def route_interface(host):
    ip = socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM)[0][4][0]
    out = subprocess.check_output(["ip", "-4", "route", "get", ip], text=True, timeout=5)
    match = re.search(r"\bdev\s+(\S+)", out)
    if not match or match[1] == "lo" or not re.fullmatch(r"[A-Za-z0-9_.-]+", match[1]):
        raise ValueError("No non-loopback Linux route to the selected peer")
    return match[1]


def node(out, total, master, peer, port, apptainer, image):
    if not ipaddress.ip_address(master).is_private:
        raise ValueError("The native rendezvous must stay on the private network")
    node_rank = int(os.environ["SLURM_NODEID"])
    node_name = os.environ["SLURMD_NODENAME"]
    interface = route_interface(peer)
    if node_rank == 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind((master, port))
    with (out / f"node-{node_rank:02d}.json").open("x", encoding="utf-8") as stream:
        json.dump({"node": node_name, "node_rank": node_rank, "interface": interface}, stream, sort_keys=True)
    script = Path(__file__).resolve(strict=True)
    argv = [
        str(apptainer), "exec", "--rocm", "--no-home", "--no-mount", "hostfs,cwd,bind-paths",
        "--bind", f"{script.parent}:{script.parent}:ro,{out}:{out}:rw,/opt/hyhal:/opt/hyhal:ro",
        str(image), "/bin/bash", "-c",
        'set -e; source /opt/dtk/env.sh; exec "$@"', "native-rank",
        "env", f"NCCL_SOCKET_IFNAME={interface}", f"GLOO_SOCKET_IFNAME={interface}", "OMP_NUM_THREADS=1",
        "NCCL_ASYNC_ERROR_HANDLING=1", "TORCH_NCCL_ASYNC_ERROR_HANDLING=1",
        "/usr/bin/python3", "-B", "-m", "torch.distributed.run",
        "--nnodes", str(total // 8), "--nproc_per_node", "8", "--node_rank", str(node_rank),
        "--master_addr", master, "--master_port", str(port), str(script), "rank", str(out), str(total),
    ]
    return subprocess.run(argv, check=False).returncode


def main():
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    part = actions.add_parser("rank")
    parent = actions.add_parser("node")
    for action in (part, parent):
        action.add_argument("output", type=Path)
        action.add_argument("total", type=int, choices=(16, 32, 64, 128))
    parent.add_argument("master")
    parent.add_argument("peer")
    parent.add_argument("port", type=int)
    parent.add_argument("apptainer", type=Path)
    parent.add_argument("image", type=Path)
    args = parser.parse_args()
    if args.action == "rank":
        worker(args.output, args.total)
        return 0
    return node(args.output, args.total, args.master, args.peer, args.port, args.apptainer, args.image)


if __name__ == "__main__":
    sys.exit(main())
