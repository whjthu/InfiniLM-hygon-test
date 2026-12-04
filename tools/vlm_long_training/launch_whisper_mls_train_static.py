"""Apply an explicit loopback TCPStore to an otherwise frozen training launch."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shlex

from audio_release_preflight import pinned, under
from launch_whisper_mls_train import compile_launch


def apply_static_rendezvous(argv, port):
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("A valid, freshly checked numeric loopback port is required")
    marker = " -m torch.distributed.run --standalone --nproc-per-node=8 "
    if argv[-1].count(marker) != 1 or "--nodes=1" not in argv or "--gres=dcu:8" not in argv:
        raise ValueError("Expected exactly the frozen single-node training launch")
    rendezvous = shlex.join([
        "-m", "torch.distributed.run", "--rdzv-backend=static", "--master-addr=127.0.0.1",
        f"--master-port={port}", "--nnodes=1", "--nproc-per-node=8",
    ])
    result = argv.copy()
    result[-1] = result[-1].replace(marker, f" {rendezvous} ", 1)
    return result


def check_original(original, amended, repair):
    isolated = {**original}
    isolated["output"] = repair["output"]
    isolated["launch"] = {**original["launch"], "labels": repair["labels"]}
    if amended != isolated:
        raise ValueError("Repair may change only the output scope and native labels")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("staging", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("amended", type=Path)
    parser.add_argument("repair", type=Path)
    parser.add_argument("--amended-sha", required=True)
    parser.add_argument("--repair-sha", required=True)
    parser.add_argument("--arm", choices=("token-mean", "utterance-mean"), required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    staging = under(project, args.staging)
    original = under(project, args.original)
    amended = under(project, args.amended)
    repair = json.loads(pinned(under(project, args.repair), args.repair_sha).read_bytes())
    exact = json.loads(pinned(original, repair["original_execution_sha256"]).read_bytes())
    successor = json.loads(pinned(amended, args.amended_sha).read_bytes())
    check_original(exact, successor, repair)
    argv = compile_launch(project, staging, amended, args.amended_sha, args.arm, 2)
    print(json.dumps(apply_static_rendezvous(argv, repair["port"])))


if __name__ == "__main__":
    main()
