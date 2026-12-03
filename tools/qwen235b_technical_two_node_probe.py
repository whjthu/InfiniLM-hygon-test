"""Exercise the exact Qwen two-node rendezvous and shared file identity with zero GRES."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import time

from check_primus_dtk_provider import read_pinned


def exchange(nodes, rank, port, plan_sha):
    timeout = 10.0
    started = time.monotonic()
    nonce = bytes.fromhex(plan_sha)
    if rank == 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.settimeout(timeout)
            listener.bind((nodes[0], port))
            listener.listen(1)
            channel, peer = listener.accept()
            with channel:
                channel.settimeout(2.0)
                received = channel.recv(len(nonce) + 1, socket.MSG_WAITALL)
                if received != nonce or peer[0] != socket.gethostbyname(nodes[1]):
                    raise ValueError("Unexpected peer or scope digest")
                channel.sendall(nonce)
    else:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as channel:
            while True:
                channel.settimeout(1.0)
                try:
                    channel.connect((nodes[0], port))
                    break
                except ConnectionRefusedError:
                    if time.monotonic() - started >= timeout:
                        raise TimeoutError("The selected peer never opened the exact port")
                    time.sleep(0.2)
            channel.settimeout(2.0)
            channel.sendall(nonce)
            channel.shutdown(socket.SHUT_WR)
            if channel.recv(len(nonce) + 1, socket.MSG_WAITALL) != nonce:
                raise ValueError("The selected peer did not echo the frozen scope")
    return time.monotonic() - started


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--nodes", nargs=2, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    rank = int(os.environ["SLURM_PROCID"])
    host = socket.gethostname().split(".", 1)[0]
    if (rank not in (0, 1) or args.nodes[rank] != host or args.nodes[0] == args.nodes[1]
            or os.environ["SLURM_JOB_ID"] != args.parent or os.environ["SLURM_LOCALID"] != "0"):
        raise ValueError("Wrong selected Slurm host, parent, or local rank")
    plan = json.loads(read_pinned(args.plan, args.plan_sha256))
    if plan["tp"] != 4 or plan["pp"] != 4 or plan["ep"] != 4 or plan["dp"] != 1:
        raise ValueError("Wrong frozen Qwen rank layout")
    elapsed = exchange(args.nodes, rank, args.port, args.plan_sha256)

    checkpoint = Path(plan["checkpoint"])
    read_pinned(checkpoint / "config.json", plan["config_sha256"])
    index = json.loads(read_pinned(checkpoint / "model.safetensors.index.json", plan["index_sha256"]))
    read_pinned(Path(plan["data"]) / "receipt.json", plan["data_receipt_sha256"])
    weights = index["weight_map"]
    if not all(Path(name).name == name for name in weights.values()):
        raise ValueError("The pinned index points outside the checkpoint")
    file_rows = []
    for name in sorted(set(weights.values())):
        stat = (checkpoint / name).stat()
        file_rows.append((name, stat.st_ino, stat.st_size))
    file_bytes = sum(row[2] for row in file_rows)
    if len(weights) != 36945 or len(file_rows) != 118 or file_bytes != 470191875040:
        raise ValueError("The two-node mount does not present the original shard inventory")
    memory = {line.partition(":")[0]: line.split()[1]
              for line in Path("/proc/meminfo").read_text().splitlines()}
    available_mib = int(memory["MemAvailable"]) // 1024
    if available_mib < 128000:
        raise ValueError("The selected host has less physical MemAvailable than the requested memory")
    print(json.dumps({
        "schema": "infinilm.qwen235b-zero-gres-two-node-preflight/v1",
        "utc": datetime.now(timezone.utc).isoformat(), "rank": rank, "host": host,
        "step": f"{args.parent}.{os.environ['SLURM_STEP_ID']}", "tcp_port": args.port,
        "tcp_verified": True, "tcp_elapsed_seconds": elapsed,
        "available_host_memory_mib": available_mib,
        "total_host_memory_mib": int(memory["MemTotal"]) // 1024,
        "config_sha256": plan["config_sha256"], "index_sha256": plan["index_sha256"],
        "data_receipt_sha256": plan["data_receipt_sha256"], "shards": len(file_rows),
        "shard_file_bytes": file_bytes, "raw_tensor_names": len(weights),
        "shard_identity_sha256": sha256(json.dumps(file_rows, separators=(",", ":")).encode()).hexdigest(),
        "checkpoint_weight_payload_bytes_read": 0,
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
