"""Render a native one- or two-node leg without submitting Slurm work."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from types import SimpleNamespace

import data_view as data
from native import ARMS, HORIZON, LAYOUTS, narrow_use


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
    if (not re.fullmatch(r"[0-9]+", parent) or len(nodes) not in LAYOUTS.values() or len(set(nodes)) != len(nodes)
            or any(not re.fullmatch(r"[A-Za-z0-9-]+", node) for node in nodes)
            or not re.fullmatch(r"eurosat-dense-[a-z0-9-]{1,54}", trial["label"])):
        raise ValueError("Invalid isolated Slurm step identities")
    if (trial["arm"] not in ARMS or phase not in ("short", "replay", "first512", "full", "continue")
            or not 1024 <= trial["port"] <= 65535 or not 1 <= trial["minutes"] <= 1440):
        raise ValueError("Unsupported arm, experiment window or local rendezvous scope")
    output = under(project, trial["output"], exists=False)
    model_view = under(project, trial["view"])
    view_receipt = data.read(data.pin(model_view / "receipt.json", trial["view_sha256"]))
    use = under(project, trial["use"])
    data.pin(use, trial["use_sha256"])
    resume = None
    if phase in ("replay", "continue"):
        resume = data.pin(under(project, trial["resume"]), trial["resume_sha256"])
    if trial.get("bounded_pilot"):
        if phase not in ("short", "replay"):
            raise ValueError("The narrow approval does not apply to long training")
        narrow_use(SimpleNamespace(project=project, output=output, arm=trial["arm"], stop=2, world=8 * len(nodes),
                   checkpoint_interval=1, resume=resume, resume_sha=trial.get("resume_sha256"),
                   use_sha=trial["use_sha256"], view_sha=trial["view_sha256"]), data.read(use),
                   {"receipt_sha256": data.RELEASE_SHA, "manifest_sha256": view_receipt["source_train_manifest_sha256"]})
        if resume:
            original_step = data.read(resume.parent / "terminal.json")["slurm"]
            if not re.fullmatch(r"[0-9]+\.[0-9]+", original_step):
                raise ValueError("An independent restart requires the original numbered pilot step")
            query = subprocess.run(["sacct", "-nP", "-S", trial["accounting_start"], "-j", original_step,
                                    "-o", "JobIDRaw,State,ExitCode"], text=True, capture_output=True,
                                   check=True, timeout=15)
            records = [row for row in query.stdout.splitlines() if row.startswith(original_step + "|")]
            if records != [original_step + "|COMPLETED|0:0"]:
                raise ValueError("The exact prior point pilot has not closed successfully")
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
    stop = {"short": 2, "replay": 2, "first512": 512, "full": HORIZON, "continue": HORIZON}[phase]
    interval = 1 if phase in ("short", "replay") else 256
    scripts = torchrun(live, ordinal, trial["port"])
    scripts.extend((str(bundle / "native.py"), "--project", str(project),
                    "--control", str(control), "train", "--output", str(out), "--arm", trial["arm"], "--view", str(scope),
                    "--view-sha", trial["view_sha256"], "--world", str(8 * len(live)), "--stop", str(stop),
                    "--checkpoint-interval", str(interval), "--use", str(auth), "--use-sha", trial["use_sha256"],
                    "--workers", str(trial["workers_per_rank"])))
    if phase in ("replay", "continue"):
        original = under(project, trial["resume"])
        binds.append(f"{original}:{original}:ro")
        scripts.extend(("--resume", str(original), "--resume-sha", trial["resume_sha256"]))
    if trial.get("bounded_pilot"):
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
