"""HPC whole-node taskctl entry for the Flash provider verification."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
import zipfile


def atomic(path, body):
    raw = (json.dumps(body, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return hashlib.sha256(raw).hexdigest()


def run(mode, bundle, checksum, request_path):
    request = json.loads(request_path.read_bytes())
    output = request_path.parent
    rank = int(os.environ["SLURM_PROCID"])
    nodes = request["resources"]["nodes"]
    if nodes != (1 if mode == "parity" else 2) or request["resources"]["devices_per_node"] != 8:
        raise ValueError("Unexpected job topology")
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != checksum:
        raise RuntimeError("The Flash software bundle changed")
    root = Path.home() / "hygon-inference-refactor-20261014"
    model = root / "models/glm53-flash-bf16-f9fed3bb-v1/model"
    runtime = root / "control/glm53-flash-code-v1/environment"
    venv = runtime / "runtime-python310-v3/venv"
    overlay = runtime / "dependency-overlay-v4/site"
    offline = Path.home() / "hygon-inference-20261013/offline-deps"
    container = root / "containers/dtk26-sandbox-r1"
    with tempfile.TemporaryDirectory(prefix=f"flash-pipeline-{rank}-", dir="/tmp") as name:
        scratch = Path(name)
        for component in ("tmp", "var-tmp", "tmp/code", "tmp/home"):
            (scratch / component).mkdir()
        with zipfile.ZipFile(bundle) as archive:
            for member in archive.namelist():
                if (not member.endswith(".py") and member != "workload.json") or Path(member).name != member:
                    raise ValueError(f"Unexpected member {member!r}")
                (scratch / "tmp/code" / member).write_bytes(archive.read(member))
        # Stage the frozen wheel once per node. Retain the verified installed tree
        # if its model source differs from the wheel.
        wheel = runtime / "wheelhouse-python310-v1/transformers-5.20.2-py3-none-any.whl"
        installed = venv / "lib/python3.10/site-packages"
        local_site = scratch / "tmp/site"
        pinned = ("models/glm5_next/modeling_glm5_next.py", "models/glm5_next/configuration_glm5_next.py",
                  "cache_utils.py", "conversion_mapping.py")
        with zipfile.ZipFile(wheel) as package:
            same_model = all(package.read("transformers/" + member) ==
                             (installed / "transformers" / member).read_bytes() for member in pinned)
            if same_model:
                for member in package.namelist():
                    if not member.startswith(("transformers/", "transformers-5.20.2.dist-info/")):
                        continue
                    if ".." in Path(member).parts:
                        raise ValueError(f"Unexpected wheel member {member!r}")
                    package.extract(member, local_site)
        atomic(output / f"runtime-{rank}.json", {"local_transformers": same_model,
                                                "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest()})
        base = ["/public/software/apps/apptainer/1.3.4/bin/apptainer", "exec", "--rocm", "--contain", "--no-home",
                "--bind", f"{root}:{root}:ro", "--bind", f"{offline}:{offline}:ro", "--bind", "/opt/hyhal:/opt/hyhal:ro",
                "--bind", f"{output}:{output}:rw", "--bind", f"{scratch}/tmp:/tmp",
                "--bind", f"{scratch}/var-tmp:/var/tmp", str(container), "bash", "-c"]
        setup = ('source /opt/dtk/env.sh; export HOME=/tmp/home TMPDIR=/tmp OMP_NUM_THREADS=2 '
                 'XDG_CACHE_HOME=/tmp/home/.cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
                 'PYTHONDONTWRITEBYTECODE=1; export PYTHONPATH="/tmp/site:$1:/tmp/code:$2:$3/src/InfiniLM/python"; '
                 'FLASH_TORCH_LIB=$("$4" -B -c \'import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec("torch").origin).parent / "lib")\'); '
                 'export LD_LIBRARY_PATH="$3/build/ops/src:$3/build/rt/src:$3/build/ccl/src:$FLASH_TORCH_LIB:/opt/hyhal/lib:${LD_LIBRARY_PATH:-}"; '
                 'shift 3; exec "$@"')
        python = str(venv / "bin/python")
        args = [python, "-B"]
        if mode != "parity":
            owners = subprocess.check_output(["scontrol", "show", "hostnames", os.environ["SLURM_STEP_NODELIST"]],
                                             text=True, timeout=12).splitlines()
            if len(owners) != nodes:
                raise RuntimeError(f"Slurm resolved {owners!r}")
            address = socket.getaddrinfo(owners[0], None, socket.AF_INET, socket.SOCK_STREAM)[0][4][0]
            port = 19000 + int(os.environ["SLURM_STEP_ID"]) % 10000
            args += ["-m", "torch.distributed.run", f"--nnodes={nodes}", "--nproc-per-node=8",
                     f"--node-rank={rank}", f"--master-addr={address}", f"--master-port={port}", "--max-restarts=0"]
        args += ["/tmp/code/experiment.py", mode, str(model), str(output)]
        started = time.monotonic()
        log = output / f"launcher-{rank}.log"
        with log.open("wb") as stream:
            try:
                timeout = {"parity": 235, "full": 1100, "bench": 3780, "long": 2880}[mode]
                process = subprocess.run(base + [setup, "flash-pipeline", str(overlay), str(offline), str(root)] + args,
                                         stdout=stream, stderr=stream, timeout=timeout)
                rc = process.returncode
            except subprocess.TimeoutExpired:
                rc = 124
        node = {"rank": rank, "hostname": socket.gethostname(), "rc": rc,
                "elapsed_seconds": time.monotonic() - started,
                "log_tail": log.read_bytes()[-16000:].decode(errors="replace")}
        atomic(output / f"launcher-{rank}.json", node)

    if rank == 0:
        peer_path = output / "launcher-1.json"
        if nodes == 2:
            for _ in range(45):
                if peer_path.is_file():
                    break
                time.sleep(1)
        files = sorted(output.glob("*.jsonl"))
        result_file = {"parity": "parity.json", "full": "answers.json", "bench": "benchmark.json",
                       "long": "benchmark.json"}[mode]
        observed = output / result_file
        peer = [json.loads(peer_path.read_bytes())] if peer_path.is_file() else []
        passed = observed.is_file() and len(peer) == nodes - 1 and all(item["rc"] == 0 for item in [node, *peer])
        report = {"mode": mode, "passed": passed, "nodes": [node, *peer],
                  "result": json.loads(observed.read_bytes()) if observed.is_file() else None,
                  "timeline": {entry.name: {"sha256": hashlib.sha256(entry.read_bytes()).hexdigest(),
                                            "bytes": entry.stat().st_size} for entry in files},
                  "native": f'{os.environ["SLURM_JOB_ID"]}.{os.environ["SLURM_STEP_ID"]}',
                  "bundle_sha256": checksum}
        report_path = output / "report.json"
        digest = atomic(report_path, report)
        target = Path(request["object_root"]) / digest
        if not target.exists():
            shutil.copyfile(report_path, target.with_suffix(".tmp"))
            target.with_suffix(".tmp").replace(target)
        atomic(output / "receipt.json", {"schema_version": 1, "attempt_id": request["attempt_id"],
               "stage": "check", "outcome": "succeeded" if passed else "failed",
               "artifacts": [{"id": "verification-report", "version": "v1", "sha256": digest}],
               "conclusion": f"Flash {mode} check passed: {passed}"})
        if not passed and rc == 0:
            rc = 1
    raise SystemExit(rc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("parity", "full", "bench", "long"))
    p.add_argument("bundle", type=Path)
    p.add_argument("checksum")
    p.add_argument("request", type=Path)
    args = p.parse_args()
    run(args.mode, args.bundle, args.checksum, args.request)
