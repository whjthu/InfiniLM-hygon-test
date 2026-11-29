"""Run one zero-DCU SDXL conditioning step and retain its cache on SCNet."""

from base64 import b64decode
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
PARENT, NODE = "1103606", "f13r1n19"
NAMES = ("sdxl_ratchet_native_conditioning.py", "sdxl_domain_native_dual_clip_preflight.py", "sdxl_domain_native_vae_preflight.py")
COLS = "JobIDRaw,JobName%120,State,ExitCode,ElapsedRaw,NodeList,AllocTRES"


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def wire(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def pin(raw):
    return dict(bytes=len(raw), SHA256=sha256(raw).hexdigest())


def put(path, data):
    with path.open("xb") as fp:
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())


def bounded(path, cap):
    with path.open("rb") as stream:
        raw = stream.read(cap + 1)
    need(len(raw) <= cap, "Unexpected artifact size")
    return raw


def query(*argv):
    proc = subprocess.run(argv, capture_output=True, check=True, timeout=10,
                          env={**os.environ, "TZ": "UTC", "LC_ALL": "C"})
    need(len(proc.stdout) <= 2 << 20, "Unexpected Slurm response extent")
    return proc.stdout.decode().splitlines()


def owner(data, request, claim_sha):
    raw = b64decode(data["claim"], validate=True)
    claim = json.loads(raw)
    need(os.getuid() == 154459 and re.fullmatch(r"[0-9a-f]{32}", request)
         and (claim["request"], claim["parent"], claim["node"], claim["DCU"]) == (request, PARENT, NODE, 0)
         and pin(raw)["SHA256"] == claim_sha and claim["CPU_GO"] is True
         and claim["training_GO"] is False and claim["GPU_GO"] is False, "Unexpected CPU-only claim")
    files = {name: b64decode(value, validate=True) for name, value in data["files"].items()}
    need(set(files) == set(NAMES) and {name: pin(raw) for name, raw in files.items()} == claim["sources"],
         "Exact CPU source payload differs")
    for key in ("user_hold", "infiniops_hold"):
        hold = b64decode(data[key], validate=True)
        need(pin(hold) == claim[key] and NODE not in json.loads(hold)["nodes"], "Node handover differs")
    [row] = query("scontrol", "show", "job", PARENT, "-o")
    job = dict(item.split("=", 1) for item in row.split() if "=" in item)
    need(job["JobState"] == "RUNNING" and job["UserId"].endswith(f"({os.getuid()})")
         and NODE in query("scontrol", "show", "hostnames", job["NodeList"]), "Unexpected CPU allocation")
    label = "sdxl-ratchet-conditioning-" + request[:12]
    ticket = ROOT / "results" / ("sdxl-ratchet-conditioning-" + request)
    ticket.mkdir(mode=0o700)
    put(ticket / "intent.json", raw)
    source = ticket / "source"
    source.mkdir(mode=0o700)
    for name, body in files.items():
        put(source / name, body)
    output = ticket / "cache"
    output.mkdir(mode=0o700)
    prefixes = (
        ROOT / "incoming/SDXL-style18-apache-new-candidate-b3e855-v1/examples/text_to_image",
        ROOT / "incoming/sdxl-dual-tokenizer-toolchest-4fd51d9d4754419faefebc46653c9b9f",
        ROOT / "incoming/sdxl-text-encoder-official-4621659-v1",
        ROOT / "incoming/sdxl-text-encoder-2-official-4621659-v1",
        ROOT / "incoming/sdxl-vae-official-4621659-abe87f3e68b84aed83a7b887e138bd32/vae",
        ROOT / "results/sdxl-cc0-ratchet-native-imagefolder-5a239b8df9b0458e81ce85ab2245b84a/imagefolder",
    )
    runtime = ROOT / "results/training-t06-sdxl-runtime-v1"
    apptainer = ["/public/software/apps/apptainer/1.3.4/bin/apptainer", "exec", "--contain", "--no-home"]
    for path in prefixes:
        apptainer += ["--bind", f"{path}:{path}:ro"]
    apptainer += ["--bind", f"{runtime}:/training-runtime:ro", "--bind", f"{source}:/scope:ro",
                  "--bind", f"{output}:/private-output:rw", "--bind", "/opt/hyhal:/opt/hyhal:ro",
                  str(ROOT / "containers/dtk26-sandbox-r1"), "/bin/bash", "--noprofile", "--norc", "-c",
                  "source /opt/dtk/env.sh >&2 && export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 "
                  "ROCR_VISIBLE_DEVICES=-1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 "
                  "PYTHONPATH=/training-runtime/site && exec "
                  + shlex.join(["python3", "-B", "/scope/" + NAMES[0], "/private-output/conditions.safetensors"])]
    cmd = ["srun", "--threads=1", f"--jobid={PARENT}", f"--job-name={label}", "--exact", "--immediate=8",
           "--nodes=1", "--ntasks=1", f"--nodelist={NODE}", "--cpus-per-task=4", "--mem=24576M",
           "--gres=none", "--time=00:03:00", "--kill-on-bad-exit=1", *apptainer]
    result = dict(request=request, attempted=True, passed=False, training_updates=0)
    try:
        with (ticket / "stdout.private").open("xb") as stdout, (ticket / "stderr.private").open("xb") as stderr:
            terminal = subprocess.run(cmd, stdout=stdout, stderr=stderr, timeout=185)
        result["srun_rc"] = terminal.returncode
        if terminal.returncode == 0:
            actual = json.loads(bounded(ticket / "stdout.private", 65536))
            step = actual["step"]
            need(re.fullmatch(PARENT + r"\.[0-9]+", step), "Unknown numbered step")
            for delay in (0, 0.5, 1, 2):
                time.sleep(delay)
                rows = [row for line in query("sacct", "-nP", "-j", step, "-o", COLS)
                        if len(row := line.split("|")) == 7 and row[0] == step]
                if len(rows) == 1 and rows[0][2] == "COMPLETED":
                    break
            need(len(rows) == 1 and rows[0][1:4] == [label, "COMPLETED", "0:0"]
                 and rows[0][5:7] == [NODE, "cpu=4,mem=24G,node=1"], "CPU accounting differs")
            need(actual["actual_DCU"] == actual["optimizer_updates"] == 0 and actual["training_rows"] == 3
                 and pin(bounded(output / "conditions.safetensors", 2 << 20)) == actual["private_cache"],
                 "Original conditioning cache was not sealed")
            result.update(passed=True, actual=actual, accounting=rows[0])
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        result.update(error_type=type(error).__name__, error_SHA256=pin(str(error).encode())["SHA256"])
    put(ticket / "terminal.json", wire(result))
    return result


if __name__ == "__main__":
    print(wire(owner(json.loads(sys.stdin.buffer.read(150000)), *BINDING)).decode(), end="", flush=True)
