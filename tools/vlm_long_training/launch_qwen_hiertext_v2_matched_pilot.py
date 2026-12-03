"""Run either matched HierText v2 context/crop Qwen qualification on one native node."""

from argparse import ArgumentParser
import ast
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time

RELEASE_SHA256 = "d98b56ab17636174f740ea86edc292f24ea069e325cae423d3283ec7fb613065"
ARMS = {"context": 2, "crop": 1}


def pinned(path, expected):
    digest = sha(path)
    if digest != expected:
        raise ValueError(f"Unexpected source or input file: {path}")
    return path


def sha(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True)
        stream.write("\n")


def load_input(project, claim, arm):
    folder = project / claim["input"]
    receipt = read(pinned(folder / "input-receipt.json", claim["input_receipt_sha256"]))
    if (receipt["receipt_sha256"] != RELEASE_SHA256
            or any(receipt[f] is not False for f in ("blind_inputs_opened", "blind_gold_opened", "publisher_private_assets_opened"))
            or receipt["real_optimizer_updates"] != 0):
        raise ValueError("Expected the HPC zero-card prepared views of the official release")
    for split, count in (("train", 42391), ("dev", 1000)):
        if receipt["counts"][split]["rows"] != count:
            raise ValueError("Training/development split count differs")
        samples = [r for r in receipt["native"] if r["split"] == split and r["arm"] == arm]
        if len(samples) != 4 or any(r["images"] != ARMS[arm] or not 0 < r["supervised_tokens"] < r["tokens"] <= 4096 for r in samples):
            raise ValueError("Missing the native training template's actual image/supervision check")
    pinned(project / claim["two_update_use"]["receipt"], claim["two_update_use"]["sha256"])
    return {split: pinned(folder / arm / (split + ".jsonl"), receipt["files"][f"{arm}/{split}.jsonl"])
            for split in ("train", "dev")}


def training_command(tools, model, output, dataset, port):
    tree = ast.parse((tools / "m01_training.py").read_text(encoding="utf8"))
    forward, = [ast.literal_eval(rec.value) for rec in tree.body if isinstance(rec, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "FORWARD" for t in rec.targets)]
    opts = dict(zip(forward[::2], forward[1::2], strict=True))
    opts.update({
        "--model": str(model), "--dataset": str(dataset["train"]), "--val_dataset": str(dataset["dev"]),
        "--output_dir": str(output / "model-output"), "--gradient_accumulation_steps": "16",
        "--learning_rate": "5e-5", "--max_steps": "640", "--eval_strategy": "steps", "--eval_steps": "80",
        "--save_strategy": "steps", "--save_steps": "80", "--save_total_limit": "3",
        # Swift exposes the template's length exception through delete plus strict dataset handling.
        "--truncation_strategy": "delete", "--strict": "true",
        "--logging_nan_inf_filter": "false", "--external_plugins": str(tools / "vlm_long_training/progress.py"),
        "--callbacks": "vlm_long_progress",
    })
    return ["python3", "-B", "-m", "torch.distributed.run", "--nnodes=1", "--nproc-per-node=8",
            "--master-addr=127.0.0.1", f"--master-port={port}", "--rdzv-conf=timeout=60",
            "/swift-runtime/site/swift/cli/sft.py", *(value for pair in opts.items() for value in pair)]


def device(launch):
    import torch

    p = read(launch)
    if (os.environ.get("SLURM_JOB_ID") != p["parent"] or not os.environ.get("SLURM_STEP_ID", "").isdecimal()
            or os.environ.get("SLURMD_NODENAME") != p["node"] or torch.version.hip != "6.3.26113"
            or torch.version.cuda or torch.cuda.device_count() != 8):
        raise ValueError("The frozen one-node eight-DCU runtime was not admitted")
    if any(Path(path).exists() for path in p["forbidden"]):
        raise ValueError("Training container exposes excluded publisher files")
    pinned(Path("/swift-runtime/site/swift/cli/sft.py"), p["swift_sft_sha256"])
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", p["port"]))
    path = launch.parent / "device-witness.json"
    write(path, {"step": p["parent"] + "." + os.environ["SLURM_STEP_ID"], "node": p["node"], "cards": 8,
                 "private_files_absent": True, "initial_checkpoint": None, "arm": p["arm"],
                 "rendezvous": {"address": "127.0.0.1", "port": p["port"], "timeout_seconds": 60}})
    os.execvp(p["train"][0], p["train"])


def prepare(project, home, claim, arm):
    sys.path.insert(0, str(home / "tools"))
    from dispatch_domain_training_batch import admit, command, slurm_steps

    for name, expected in claim["source_files"].items():
        pinned(home / name, expected)
    runtime = claim["runtime"]
    worker = project / runtime["worker"]
    for name, expected in claim["worker_source_files"].items():
        pinned(worker / name, expected)
    model = project / runtime["model"]
    pinned(model / "config.json", runtime["model_config_sha256"])
    data = load_input(project, claim, arm)
    placement = claim["arms"][arm]
    node, label, port = (placement[k] for k in ("node", "label", "port"))
    output = project / placement["output"]
    parent = claim["parent"]
    prior = command("sacct", "-nP", "-S", claim["accounting_start"], "-j", parent, "-o", "JobIDRaw,JobName%120")
    if (output.exists() or any(line.split("|")[-1].strip() == label for line in prior.splitlines())
            or any(row.get("Name") == label for row in slurm_steps(parent))):
        raise ValueError("This independent arm already has an original run or output")
    admit(home, {"parent": parent, "nodes": [node], "cards": 8, "minutes": claim["minutes"]})
    tools = home / "tools"
    train = training_command(worker, model, output, data, port)
    # Keep the frozen M01 option definitions while selecting the reviewed two-update callback.
    train[train.index("--external_plugins") + 1] = str(tools / "vlm_long_training/progress.py")
    release = project / claim["release"]
    photo_legacy = project / claim["legacy_photos"]
    crop_legacy = project / claim["legacy_crops"]
    media = [release / "crop", crop_legacy / "train", crop_legacy / "dev"]
    if arm == "context":
        media.extend((release / "photo", photo_legacy / "train", photo_legacy / "dev"))
    for folder in media:
        if not folder.is_dir():
            raise ValueError(f"Missing prepared media directory: {folder}")
    excludes = [str(release / name) for name in ("assets.private.jsonl", "gold.private.jsonl", "test.jsonl")]
    excludes.extend(str(photo_legacy / name) for name in ("assets.private.jsonl", "gold.private.jsonl", "test.jsonl", "test"))
    excludes.extend(str(crop_legacy / name) for name in ("assets.private.jsonl", "gold.private.jsonl", "test.jsonl", "test"))
    framework = project / runtime["framework"]
    pinned(project / runtime["library_mounts"]["/swift-runtime"] / "site/swift/cli/sft.py", runtime["swift_sft_sha256"])
    mounts = [f"{p}:{p}:ro" for p in (home, model, framework, *media, *data.values())]
    mounts.extend(f"{project / value}:{target}:ro" for target, value in runtime["library_mounts"].items())
    mounts.extend((f"{output}:{output}:rw", "/opt/hyhal:/opt/hyhal:ro"))
    cache = output / "runtime-home"
    variables = {
        "VLM_WORLD_SIZE": 8, "VLM_TARGET_STEPS": 640, "VLM_VALIDATION_UPDATES": 2, "TRAINING_FLOW_DIR": output,
        "HOME": cache, "HF_HOME": cache, "XDG_CACHE_HOME": cache / "xdg",
        "MIOPEN_USER_DB_PATH": cache / "miopen-db", "MIOPEN_CUSTOM_CACHE_DIR": cache / "miopen-kernels",
        "HF_HUB_OFFLINE": 1, "TRANSFORMERS_OFFLINE": 1, "PYTHONNOUSERSITE": 1, "OMP_NUM_THREADS": 2,
        "PYTHONPATH": f"/vision:/processor:/swift-runtime/site:{framework}",
    }
    shell = "set -e; source /opt/dtk/env.sh; exec " + shlex.join([
        "env", *(f"{key}={value}" for key, value in variables.items()), "python3", "-B",
        str(Path(__file__).resolve()), "--device", str(output / "training-scope.json"),
    ])
    argv = ["srun", f"--jobid={parent}", "--nodes=1", "--ntasks=1", "--exact", "--gres=dcu:8", "--immediate=12",
            "--kill-on-bad-exit=1", f"--mem={claim['memory_MiB']}M", f"--time={claim['minutes']}", f"--nodelist={node}",
            f"--job-name={label}", "env", "-u", "APPTAINER_BIND", "-u", "APPTAINER_BINDPATH", "-u", "APPTAINER_MOUNT",
            "-u", "SINGULARITY_BIND", "-u", "SINGULARITY_BINDPATH", "-u", "SINGULARITY_MOUNT",
            "/public/software/apps/apptainer/1.3.4/bin/apptainer", "exec", "--rocm",
            "--no-mount", "home,cwd,hostfs,bind-paths", "--bind", ",".join(mounts), str(project / runtime["container"]),
            "/bin/bash", "-c", shell]
    return output, {"arm": arm, "parent": parent, "label": label, "node": node, "argv": argv, "train": train,
                    "forbidden": excludes, "input_receipt_sha256": claim["input_receipt_sha256"],
                    "port": port, "swift_sft_sha256": runtime["swift_sft_sha256"],
                    "optimizer_horizon": 640, "updates": 2, "global_batch": 128, "resume_from": None}


def submit(output, scope):
    from dispatch_domain_training_batch import slurm_steps

    output.mkdir(mode=0o700)
    for leaf in ("miopen-db", "miopen-kernels", "xdg"):
        (output / "runtime-home" / leaf).mkdir(parents=True, mode=0o700)
    write(output / "training-scope.json", scope)
    with (output / "supervisor.log").open("xb") as stream:
        proc = subprocess.Popen(scope["argv"], stdin=subprocess.DEVNULL, stdout=stream, stderr=stream,
                                cwd="/", start_new_session=True, env=dict(os.environ, TZ="UTC", LC_ALL="C"))
    write(output / "supervisor.json", {"pid": proc.pid})
    for _ in range(8):
        matches = [step for step in slurm_steps(scope["parent"]) if step.get("Name") == scope["label"]]
        if matches:
            step, = matches
            receipt = {"step": step["StepId"], "state": step["State"], "tres": step["TRES"], "node": step["NodeList"]}
            write(output / "submission.json", receipt)
            return receipt
        if proc.poll() is not None:
            break
        time.sleep(1)
    return {"state": "NATIVE_STEP_UNCONFIRMED", "supervisor_rc": proc.poll(), "pid": proc.pid}


def readback(project, home, claim, arm):
    sys.path.insert(0, str(home / "tools"))
    from dispatch_domain_training_batch import command

    out = project / claim["arms"][arm]["output"]
    record, device = (read(out / name) for name in ("submission.json", "device-witness.json"))
    step = record["step"]
    rows = command("sacct", "-nP", "-S", claim["accounting_start"], "-j", step,
                   "-o", "JobIDRaw,JobName%120,State,ExitCode,AllocTRES").splitlines()
    status, = [line.split("|") for line in rows if line.startswith(step + "|")]
    if (status[:4] != [step, claim["arms"][arm]["label"], "COMPLETED", "0:0"] or "gres/dcu=8" not in status[4].split(",")
            or device["step"] != step or not device["private_files_absent"]):
        raise ValueError("The exact training arm did not complete with its requested device scope")
    scheduler = read(out / "scheduler-witness.json")
    actual = tuple(scheduler[k] for k in ("horizon", "scheduler", "configured_learning_rate", "gradient_accumulation",
                                          "world_size", "validation_updates"))
    delta = read(out / "parameter-update.json")
    if (actual != (640, "cosine", 5e-5, 16, 8, 2) or delta["global_step"] != 2 or delta["started_global_step"] != 0
            or delta["final_sha256"] == delta["initial_sha256"] or not delta["tensors"]):
        raise ValueError("The actual updates, parameter change, or scheduler differ")
    checkpoint = out / "model-output/checkpoint-2"
    required = ["adapter_model.safetensors", "adapter_config.json", "trainer_state.json", "optimizer.pt", "scheduler.pt",
                *(f"rng_state_{rank}.pth" for rank in range(8))]
    if not all((checkpoint / name).is_file() and (checkpoint / name).stat().st_size > 0 for name in required):
        raise ValueError("Missing restart members")
    losses = [row for row in map(json.loads, (out / "loss.jsonl").read_text(encoding="utf8").splitlines()) if "loss" in row]
    if (read(checkpoint / "trainer_state.json")["global_step"] != 2 or {loss["global_step"] for loss in losses} != {1, 2}
            or any(not isfinite(row["loss"]) for row in losses)):
        raise ValueError("Missing two real finite loss rows or checkpoint step")
    result = {"arm": arm, "step": step, "updates": 2, "scheduler": scheduler, "losses": losses,
              "checkpoint": str(checkpoint), "members": {name: sha(checkpoint / name) for name in required},
              "restoration_inputs_present": True, "restore_replay_run": False, "formal_640_run": False}
    write(out / "independent-cp2.json", result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", type=Path)
    parser.add_argument("home", nargs="?", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--readback", action="store_true")
    mode.add_argument("--device", type=Path)
    args = parser.parse_args()
    if args.device:
        return device(args.device)
    if not (args.project and args.home and args.arm):
        parser.error("Provide project, home and arm")
    claim = read(args.home / "claim.json")
    if args.readback:
        result = readback(args.project, args.home, claim, args.arm)
    else:
        output, scope = prepare(args.project, args.home, claim, args.arm)
        result = submit(output, scope) if args.submit else {"state": "PREFLIGHT_ONLY", **scope}
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
