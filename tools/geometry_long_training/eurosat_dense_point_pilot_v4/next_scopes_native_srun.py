"""Render a native one- or two-node leg without submitting Slurm work."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from types import SimpleNamespace

import data_view as data
from native import use_decision


APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
CONTAINER = "containers/dtk26-sandbox-r1"
SHELL = 'set -e; source /opt/dtk/env.sh; exec "$@"'
SCRIPT = Path(__file__).resolve()


def under(project, value, *, exists=True):
    path = (project / value).resolve(strict=exists)
    mount_path = str(path)[len(path.drive):]
    if path == project or not path.is_relative_to(project) or any(char in mount_path for char in (",", ":", "\n")):
        raise ValueError("Use a scoped shared path without mount delimiters")
    return path


def validate(project, trial):
    parent, nodes = trial["parent"], trial["nodes"]
    phase = trial["phase"]
    if (not re.fullmatch(r"[0-9]+", parent) or len(nodes) != 1
            or not re.fullmatch(r"[A-Za-z0-9-]+", nodes[0])
            or not re.fullmatch(r"eurosat-dense-[a-z0-9-]{1,54}", trial["label"])):
        raise ValueError("Invalid scoped single-node Slurm identity")
    if (phase, trial["arm"]) not in (("first512", "point"), ("short", "spatial")):
        raise ValueError("This source only executes the point first leg or separate spatial qualification")
    if (not 1024 <= trial["port"] <= 65535 or not 1 <= trial["minutes"] <= 180
            or trial["memory_mib"] != 96000 or trial["workers_per_rank"] != 0
            or "resume" in trial or "resume_sha256" in trial):
        raise ValueError("Unsupported runtime or restart for these exact fresh scopes")
    output = under(project, trial["output"], exists=False)
    view = under(project, trial["view"])
    receipt = data.read(data.pin(view / "receipt.json", trial["view_sha256"]))
    use_decision(SimpleNamespace(project=project, output=output, arm=trial["arm"], world=8,
                 stop=512 if phase == "first512" else 2, checkpoint_interval=256 if phase == "first512" else 1,
                 resume=None, resume_sha=None, bounded_pilot=phase == "short", use=under(project, trial["use"]),
                 use_sha=trial["use_sha256"], view_sha=trial["view_sha256"]), receipt)
    if not output.parent.is_dir() or output.exists():
        raise ValueError("Pick a new attempt under the exact prepared output parent")
    return output


def render(project, trial_path, pin, trial):
    validate(project, trial)
    nodes = trial["nodes"]
    return ["srun", "--jobid=" + trial["parent"], f"--nodes={len(nodes)}", f"--ntasks={len(nodes)}",
            "--ntasks-per-node=1", "--exact", "--gres=dcu:8", "--immediate=15", "--kill-on-bad-exit=1",
            f"--nodelist={','.join(nodes)}", f"--time={trial['minutes']}", f"--mem={trial['memory_mib']}M",
            f"--job-name={trial['label']}", "/usr/local/python3.12/bin/python3", "-B", str(SCRIPT),
            "worker", str(project), str(trial_path), "--trial-sha", pin]


def torchrun(nodes, ordinal, port):
    # --standalone replaces the endpoint with localhost:0. The target container
    # cannot resolve localhost, so use the admitted TCP port and an IPv4 literal.
    host = "127.0.0.1" if len(nodes) == 1 else nodes[0]
    return ["python3", "-B", "-m", "torch.distributed.run", "--rdzv_backend=static",
            f"--master_addr={host}", f"--master_port={port}", f"--node_rank={ordinal}",
            f"--nnodes={len(nodes)}", "--nproc-per-node=8"]


def worker(project, trial, out):
    if (not os.environ["SLURM_STEP_ID"].isdecimal() or os.environ["SLURM_JOB_ID"] != trial["parent"]
            or int(os.environ["SLURM_STEP_NUM_NODES"]) != len(trial["nodes"])):
        raise ValueError("Expected the exact admitted native GPU allocation")
    cp = subprocess.run(["scontrol", "show", "hostnames", os.environ["SLURM_STEP_NODELIST"]], text=True,
                        check=True, capture_output=True, timeout=12)
    live = cp.stdout.splitlines()
    if set(live) != set(trial["nodes"]) or len(live) != len(trial["nodes"]):
        raise ValueError("Actual Slurm membership differs from the sealed trial")
    node = os.environ["SLURMD_NODENAME"]
    ordinal = live.index(node)
    bundle = SCRIPT.parent
    scope = under(project, trial["view"])
    auth = under(project, trial["use"])
    control = under(project, trial["control"])
    data.pin(control, data.CONTROL_SHA)
    # The original failed rendezvous may have left a sibling cache next to the still-unused output.
    cache = out.parent / (trial["label"] + f"-runtime-{ordinal}")
    for name in ("miopen-db", "miopen-kernels", "xdg"):
        (cache / name).mkdir(parents=True, mode=0o700)
    binds = [f"{source}:{source}:ro" for source in (bundle, scope, auth, control)]
    binds.extend((f"{out.parent}:{out.parent}:rw", "/opt/hyhal:/opt/hyhal:ro"))
    phase = trial["phase"]
    stop, interval = (512, 256) if phase == "first512" else (2, 1)
    scripts = torchrun(live, ordinal, trial["port"])
    scripts.extend((str(bundle / "native.py"), "--project", str(project),
                    "--control", str(control), "train", "--output", str(out), "--arm", trial["arm"], "--view", str(scope),
                    "--view-sha", trial["view_sha256"], "--world", str(8 * len(live)), "--stop", str(stop),
                    "--checkpoint-interval", str(interval), "--use", str(auth), "--use-sha", trial["use_sha256"],
                    "--workers", str(trial["workers_per_rank"])))
    if phase == "short":
        scripts.append("--bounded-pilot")
    common = dict(HOME=cache, XDG_CACHE_HOME=cache / "xdg", MIOPEN_USER_DB_PATH=cache / "miopen-db",
                  MIOPEN_CUSTOM_CACHE_DIR=cache / "miopen-kernels", OMP_NUM_THREADS=1, PYTHONNOUSERSITE=1,
                  PYTHONUNBUFFERED=1, OPENBLAS_NUM_THREADS=1)
    cmd = [APPTAINER, "exec", "--rocm", "--no-mount", "home,cwd,hostfs,bind-paths", "--bind", ",".join(binds),
           str(under(project, CONTAINER)), "/bin/bash", "-c", SHELL, "dense-srun-head", "env",
           *(f"{key}={value}" for key, value in common.items()), *scripts]
    os.chdir("/")
    env = {k: v for k, v in os.environ.items() if k not in (
        "APPTAINER_BIND", "APPTAINER_BINDPATH", "APPTAINER_MOUNT", "SINGULARITY_BIND",
        "SINGULARITY_BINDPATH", "SINGULARITY_MOUNT")}
    os.execve(APPTAINER, cmd, env)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("render", "worker"))
    parser.add_argument("project", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--trial-sha", required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    filename = under(project, args.trial)
    trial = data.read(data.pin(filename, args.trial_sha))
    if args.mode == "render":
        argv = render(project, filename, args.trial_sha, trial)
        print(json.dumps({"state": "RENDERED_NO_SUBMISSION", "argv": argv, "command": shlex.join(argv)}))
    else:
        worker(project, trial, validate(project, trial))


if __name__ == "__main__":
    main()
