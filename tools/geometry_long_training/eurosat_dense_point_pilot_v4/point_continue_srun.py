"""Build the exact one-node native EuroSAT point continuation command."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
import subprocess

import data_view as inputs
import point_continue_native as training


HERE = Path(__file__).resolve().parent
APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
HOST_PYTHON = "/usr/local/python3.12/bin/python3"


def prepared(project, recipe):
    if (recipe["parent"] != "1103606" or not re.fullmatch(r"[A-Za-z0-9-]+", recipe["node"])
            or recipe["label"] != "eurosat-dense-point-continue-513-1536-v1" or recipe["memory_mib"] != 96000
            or recipe["minutes"] != 180 or recipe["port"] != 49068):
        raise ValueError("The point restart requires its exact one-node recipe and deadline")
    manifests = {
        "control": recipe["control"], "view": recipe["view"], "use": recipe["use"],
        "resume": training.ORIGINAL + "/cp00512.pt", "proof": training.ORIGINAL + "/independent-first512-readback.json",
    }
    paths = {key: (project / name).resolve(strict=True) for key, name in manifests.items()}
    if any(path != project / manifests[key] or any(ch in str(path) for ch in ",:\n") for key, path in paths.items()):
        raise ValueError("Use the precise scoped training paths without redirects or bind separators")
    inputs.pin(paths["control"], inputs.CONTROL_SHA)
    out = project / training.CONTINUATION
    if out.exists() or out.is_symlink() or not out.parent.is_dir() or out.parent != out.parent.resolve(strict=True):
        raise ValueError("A new non-aliased continuation directory is required")
    payload = [str(HERE / "point_continue_native.py"), "--project", str(project), "--output", str(out),
               "--view-sha", recipe["view_sha256"], "--use-sha", training.POINT_USE_SHA,
               "--resume-sha", training.SOURCE_CHECKPOINT, "--proof-sha", training.READBACK]
    for key, path in paths.items():
        payload.extend(("--" + key, str(path)))
    return out, paths, payload


def render(project, file, expected, recipe, payload):
    probe = subprocess.run([HOST_PYTHON, "-B", *payload, "--check-only"], check=True, capture_output=True,
                           text=True, timeout=20)
    checked = json.loads(probe.stdout)
    if checked != {"validated": True, "before": 512, "through": 1536, "world": 8, "batch": 64, "actual_updates": 0}:
        raise ValueError("The exact independent checkpoint and point usage did not preflight")
    return ["srun", "--jobid=" + recipe["parent"], "--nodes=1", "--ntasks=1", "--ntasks-per-node=1",
            "--exact", "--gres=dcu:8", "--immediate=15", "--kill-on-bad-exit=1", "--nodelist=" + recipe["node"],
            f'--time={recipe["minutes"]}', f'--mem={recipe["memory_mib"]}M', "--job-name=" + recipe["label"],
            HOST_PYTHON, "-B", str(HERE / "point_continue_srun.py"), "worker", str(project), str(file),
            "--recipe-sha", expected]


def worker(project, recipe, out, paths, payload):
    node = recipe["node"]
    if (os.environ["SLURM_JOB_ID"] != recipe["parent"] or not os.environ["SLURM_STEP_ID"].isdecimal()
            or os.environ["SLURM_STEP_NODELIST"] != node or os.environ["SLURMD_NODENAME"] != node):
        raise ValueError("The exact once-admitted eight-DCU node is required")
    cache = out.parent / (recipe["label"] + "-runtime")
    for name in ("xdg", "miopen-db", "miopen-kernels"):
        (cache / name).mkdir(mode=0o700, parents=True)
    env = {"HOME": cache, "XDG_CACHE_HOME": cache / "xdg", "MIOPEN_USER_DB_PATH": cache / "miopen-db",
           "MIOPEN_CUSTOM_CACHE_DIR": cache / "miopen-kernels", "OMP_NUM_THREADS": 1,
           "OPENBLAS_NUM_THREADS": 1, "PYTHONNOUSERSITE": 1, "PYTHONUNBUFFERED": 1}
    binds = [f"{path}:{path}:ro" for path in (HERE, *paths.values())]
    binds.extend((f"{out.parent}:{out.parent}:rw", "/opt/hyhal:/opt/hyhal:ro"))
    command = [APPTAINER, "exec", "--rocm", "--no-mount", "home,cwd,hostfs,bind-paths", "--bind", ",".join(binds),
               str(project / "containers/dtk26-sandbox-r1"), "/bin/bash", "-c", 'set -e; source /opt/dtk/env.sh; exec "$@"',
               "eurosat-point-continue", "env", *(f"{key}={value}" for key, value in env.items()),
               "python3", "-B", "-m", "torch.distributed.run", "--rdzv_backend=static", "--nnodes=1",
               "--nproc-per-node=8", "--node_rank=0", "--master_addr=127.0.0.1", f'--master_port={recipe["port"]}',
               *payload]
    os.chdir("/")
    inherited = {k: v for k, v in os.environ.items() if k not in ("APPTAINER_BIND", "APPTAINER_BINDPATH",
                 "APPTAINER_MOUNT", "SINGULARITY_BIND", "SINGULARITY_BINDPATH", "SINGULARITY_MOUNT")}
    os.execve(APPTAINER, command, inherited)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("render", "worker"))
    cli.add_argument("project", type=Path)
    cli.add_argument("recipe", type=Path)
    cli.add_argument("--recipe-sha", required=True)
    a = cli.parse_args()
    project = a.project.resolve(strict=True)
    recipe = inputs.read(inputs.pin(a.recipe, a.recipe_sha))
    out, paths, payload = prepared(project, recipe)
    if a.mode == "render":
        argv = render(project, a.recipe, a.recipe_sha, recipe, payload)
        print(json.dumps({"state": "RENDERED_NO_SUBMISSION", "argv": argv}))
    else:
        worker(project, recipe, out, paths, payload)


if __name__ == "__main__":
    main()
