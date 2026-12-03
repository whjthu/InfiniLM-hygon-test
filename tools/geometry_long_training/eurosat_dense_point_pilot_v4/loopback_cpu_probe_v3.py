"""Test the replacement static loopback rendezvous in the original DTK container."""

from argparse import ArgumentParser
from datetime import timedelta
from pathlib import Path
import json
import os
import re
import socket
import subprocess


PYTHON = "/usr/local/python3.12/bin/python3"
APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
CONTAINER = "containers/dtk26-sandbox-r1"
PACKAGE = "incoming/eurosat-dense-point-static-loopback-probe-v3"
LABEL = "eurosat-dense-point-static-loopback-probe-v3"
PARENT = "1103606"
PORT = 49062
HOST = "127.0.0.1"
WORLD = 2


def rank_worker():
    import torch
    import torch.distributed as dist

    if (torch.cuda.device_count() != 0 or os.environ.get("MASTER_ADDR") != HOST
            or os.environ.get("MASTER_PORT") != str(PORT) or int(os.environ["WORLD_SIZE"]) != WORLD
            or not torch.version.hip or not dist.is_gloo_available()):
        raise ValueError("Requires the DTK CPU-only workers and exact IPv4 static endpoint")
    addr = socket.getaddrinfo(HOST, PORT, socket.AF_INET, socket.SOCK_STREAM, 0, socket.AI_NUMERICHOST)
    if not addr or any(entry[4] != (HOST, PORT) for entry in addr):
        raise ValueError("Numeric loopback lookup produced an unexpected address")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(seconds=25))
    try:
        rank = dist.get_rank()
        value = torch.tensor(rank + 1, dtype=torch.int64)
        dist.all_reduce(value)
        dist.barrier()
        if value.item() != 3 or dist.get_world_size() != WORLD:
            raise ValueError("Both real CPU ranks must participate in the collective")
        record = {"rank": rank, "world": WORLD, "backend": "gloo", "sum": int(value),
                  "endpoint": f"{HOST}:{PORT}", "visible_dcu": 0, "torch": str(torch.__version__),
                  "hip": torch.version.hip}
        line = (json.dumps(record, separators=(",", ":")) + "\n").encode()
        if len(line) >= 4096 or os.write(1, line) != len(line):
            raise RuntimeError("Could not write the complete rank witness")
    finally:
        dist.destroy_process_group()


def torchrun(script):
    return ["python3", "-B", "-m", "torch.distributed.run", "--rdzv_backend=static",
            f"--master_addr={HOST}", f"--master_port={PORT}", "--node_rank=0", "--nnodes=1",
            f"--nproc-per-node={WORLD}", "--rdzv_conf=timeout=35", "--max_restarts=0", str(script), "rank"]


def exact_step_fields(raw, step):
    lines = [dict(re.findall(r"([A-Za-z0-9_]+)=([^ ]*)", line)) for line in raw.splitlines() if line.strip()]
    matching = [entry for entry in lines if entry.get("StepId") == step]
    if len(matching) != 1:
        raise ValueError("Cannot bind exactly one row for the original numbered Slurm step")
    return matching[0]


def slurm_step():
    step = os.environ.get("SLURM_STEP_ID", "")
    if not step.isdecimal() or os.environ.get("SLURM_JOB_ID") != PARENT:
        raise ValueError("The probe only runs in a numbered step under the project allocation")
    step = PARENT + "." + step
    reply = subprocess.run(["scontrol", "show", "step", "-o", step], capture_output=True,
                           text=True, timeout=12, check=True)
    fields = exact_step_fields(reply.stdout, step)
    if (fields["StepId"] != step or fields["Name"] != LABEL or fields["NodeList"] != os.environ["SLURMD_NODENAME"]
            or "gres/gpu" in fields["TRES"] or "gres/dcu" in fields["TRES"]):
        raise ValueError("The exact Slurm step is outside the zero-device probe scope")
    return step


def rank_records(output):
    decoder = json.JSONDecoder()
    records = []
    expected = {"rank", "world", "backend", "sum", "endpoint", "visible_dcu", "torch", "hip"}
    for line in output.splitlines():
        remainder = line.lstrip()
        if not remainder.startswith('{"rank":'):
            continue
        while remainder:
            record, end = decoder.raw_decode(remainder)
            if (not isinstance(record, dict) or set(record) != expected or type(record["rank"]) is not int
                    or record["rank"] not in (0, 1) or record["world"] != WORLD or record["backend"] != "gloo"
                    or record["sum"] != 3 or record["visible_dcu"] != 0
                    or record["endpoint"] != f"{HOST}:{PORT}" or not record["hip"] or not record["torch"]):
                raise ValueError("Insufficient native two-rank witness")
            records.append(record)
            remainder = remainder[end:].lstrip()
    return records


def execute(project):
    step = slurm_step()
    script = Path(__file__).resolve(strict=True)
    if script.parent != (project / PACKAGE).resolve(strict=True):
        raise ValueError("Probe must execute only from its frozen project package")
    sandbox = (project / CONTAINER).resolve(strict=True)
    if not sandbox.is_relative_to(project):
        raise ValueError("Unexpected DTK sandbox")
    binds = f"{script.parent}:{script.parent}:ro,/opt/hyhal:/opt/hyhal:ro"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("APPTAINER_", "SINGULARITY_"))}
    cmd = [APPTAINER, "exec", "--no-mount", "home,cwd,hostfs,bind-paths", "--bind", binds, str(sandbox),
           "/bin/bash", "-c", 'set -e; source /opt/dtk/env.sh; exec "$@"', "d02-static-tcpstore", "env",
           "HOME=/tmp", "HIP_VISIBLE_DEVICES=", "ROCR_VISIBLE_DEVICES=", "CUDA_VISIBLE_DEVICES=",
           "GLOO_SOCKET_IFNAME=lo", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "PYTHONNOUSERSITE=1",
           *torchrun(script)]
    result = subprocess.run(cmd, cwd="/", env=env, text=True, capture_output=True, timeout=85)
    try:
        records = rank_records(result.stdout)
    except ValueError:
        records = []
    if result.returncode != 0 or sorted(record["rank"] for record in records) != [0, 1]:
        print(json.dumps({"state": "STATIC_RENDEZVOUS_FAILED", "slurm": step, "returncode": result.returncode,
                          "rank_records": records, "stdout_tail": result.stdout[-1200:],
                          "stderr_tail": result.stderr[-1200:]}), flush=True)
        raise SystemExit(1)
    print(json.dumps({"state": "STATIC_RENDEZVOUS_CPU_PASS", "slurm": step, "rank_records": records,
                      "node": os.environ["SLURMD_NODENAME"], "dcu": 0, "model_or_data_loaded": False}), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("host", "rank"))
    parser.add_argument("project", nargs="?", type=Path)
    args = parser.parse_args()
    if args.phase == "host" and args.project:
        execute(args.project.resolve(strict=True))
    elif args.phase == "rank" and args.project is None:
        rank_worker()
    else:
        parser.error("Only host takes the exact shared project path")


if __name__ == "__main__":
    main()
