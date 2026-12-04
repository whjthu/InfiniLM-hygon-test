"""Run the frozen 640-update single-node ART02 program in recorded Slurm legs."""

from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import subprocess
import sys
from time import monotonic, sleep

import m01_training as m01
from collect_cluster_workbench_slurm import fields


RUN = "results/qwen-art02-visual-grounding-single-node640-v1"
DATA = "results/qwen-art02-visual-grounding-input-v1"
DATA_SHA = "e5e568cf14299eff7e9bf69c3893cb78edbe063a2ed4542f2d4a2eec19b706d5"
CONTRACT_SHA = "d592680f48d5e166490ceaf81353ee46fc48d75b7281167fa82bff43655988e4"
QUALIFIED = "results/qwen-art02-visual-grounding-pilot640-v1/independent-cp2-readback.json"
QUALIFIED_SHA = "bba49ff70efbc943297bf3f00702182d58a5ad812877272c24c6660b53ed8649"
ACCOUNTING_START = "2026-12-03T00:00:00"
HORIZON, LEG, BATCH = 640, 80, 128
PARENT, PORT, MINUTES, RATE = "1103606", 49320, 480, 0.00005
HOLD_PINS = {
    "user-slurm-node-holds.json": "96b757b338e00c80c092ccc67550355bc6f15986ada79d0d0420a3c9e79155c5",
    "infiniops-slurm-node-hold.json": "417a81b80b826677a00e636d75879bb51ae03a9c97b4dfff31cfd371bd5dd779",
}


def query(*argv):
    return subprocess.run(argv, env={**os.environ, "TZ": "UTC", "LC_ALL": "C"}, capture_output=True,
                          text=True, check=True, timeout=15).stdout.splitlines()


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def check_pin(path, pin):
    if digest(path) != pin:
        raise ValueError(f"Original declared input changed: {path.name}")
    return read(path)


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True)
        stream.write("\n")


def fixed_data(project):
    dataset = (project / DATA).resolve(strict=True)
    ready = check_pin(dataset / "data/data.json", DATA_SHA)
    check_pin(dataset / "dataset-contract.json", CONTRACT_SHA)
    proven = check_pin(project / QUALIFIED, QUALIFIED_SHA)
    if (proven["training_step"] != "1103606.7706" or proven["reload_step"] != "1103606.7729"
            or proven["actual_rows_per_update"] != [128, 128] or proven["adapter_tensors"] != 504
            or proven["data_manifest_sha256"] != DATA_SHA or ready["rows"] != {"train": 12800, "dev": 1024}
            or (dataset / "data/test.jsonl").exists()):
        raise ValueError("Expected the qualified original train/dev view")
    m01.check_data(dataset)
    return dataset


def step_state(step):
    if not re.fullmatch(r"1103606\.[0-9]+", step):
        raise ValueError("Expected an original numbered Slurm step")
    matching = [record.split("|") for record in query(
        "sacct", "-nP", "-S", ACCOUNTING_START, "-j", step, "-o", "JobIDRaw,State,ExitCode")
                if record.startswith(step + "|")]
    if len(matching) > 1:
        raise ValueError("Ambiguous original Slurm step")
    return matching[0] if matching else None


def successful_step(step):
    until = monotonic() + 45
    while True:
        current = step_state(step)
        if current is not None and current[1] not in {"PENDING", "CONFIGURING", "RUNNING", "COMPLETING"}:
            if current != [step, "COMPLETED", "0:0"]:
                raise ValueError(f"Original native training attempt failed: {current}")
            return current
        if monotonic() >= until:
            raise ValueError("Original native accounting still requires reconciliation")
        sleep(min(2, max(0, until - monotonic())))


def prior_checkpoint(run, stop):
    start = stop - LEG
    if start == 0:
        return None
    previous = run / f"leg-{start:03}"
    finished = read(previous / "formal-leg-result.json")
    step = finished["step"]
    checkpoint = Path(finished["checkpoint"]).resolve(strict=True)
    if (finished["last_update"] != start or finished["actual_exposures"] != LEG * BATCH
            or finished["data_manifest_sha256"] != DATA_SHA or finished["horizon"] != HORIZON
            or checkpoint != previous / "model-output" / f"checkpoint-{start}"
            or checkpoint != dict(m01.checkpoints(previous, 8)).get(start)
            or step_state(step) != [step, "COMPLETED", "0:0"]):
        raise ValueError("Expected the exact successful immediately preceding checkpoint")
    if set(finished["checkpoint_sha256"]) != set(checkpoint_members()):
        raise ValueError("Incomplete preceding checkpoint inventory")
    for name, expected in finished["checkpoint_sha256"].items():
        if digest(checkpoint / name) != expected:
            raise ValueError("Checkpoint member changed before restart")
    return checkpoint


def checkpoint_members():
    return ("adapter_model.safetensors", "adapter_config.json", "optimizer.pt", "scheduler.pt", "trainer_state.json",
            *(f"rng_state_{rank}.pth" for rank in range(8)))


def validate_node(node):
    if not re.fullmatch(r"f[0-9]+r[0-9]+n[0-9]+", node):
        raise ValueError("Expected one native project node")
    job, = map(fields, query("scontrol", "show", "job", "-o", PARENT))
    if (job.get("JobState") != "RUNNING" or not job["UserId"].endswith(f"({os.getuid()})")
            or node not in query("scontrol", "show", "hostnames", job["NodeList"])
            or datetime.fromisoformat(job["EndTime"]).replace(tzinfo=timezone.utc) - datetime.now(timezone.utc)
            <= timedelta(minutes=MINUTES + 2)):
        raise ValueError("Owned project Slurm allocation must cover the full leg")
    holds = Path(__file__).resolve().parents[1] / "coordination/training"
    for filename, pin in HOLD_PINS.items():
        record = check_pin(holds / filename, pin)
        if record["state"] != "RELEASED_BY_USER" and node in record["nodes"]:
            raise ValueError("User hold intersects this node")
    info, = map(fields, query("scontrol", "show", "node", "-o", node))
    if (info["State"] not in {"ALLOCATED", "MIXED"} or "gres/dcu=8" not in info["CfgTRES"]
            or int(info["FreeMem"]) < 224000):
        raise ValueError("Need the full original 8-card machine and memory footprint")
    for entry in map(fields, query("scontrol", "show", "step", "-o", PARENT)):
        if (entry.get("State") in {"CONFIGURING", "PENDING", "RUNNING", "COMPLETING"}
                and entry.get("StepId") not in {PARENT + ".7174", PARENT + ".extern"}
                and entry.get("NodeList") and node in query("scontrol", "show", "hostnames", entry["NodeList"])):
            raise ValueError("Node currently has a substantive job")


def argv_for(project, node, dataset, destination, stop, previous):
    label = f"qwen-art02-single-node-leg-{stop:03}"
    accounting = query("sacct", "-nP", "-S", ACCOUNTING_START, "-j", PARENT, "-o", "JobIDRaw,JobName%120")
    if any(line.split("|")[-1].strip() == label for line in accounting) or destination.exists():
        raise ValueError("Original leg already exists and needs reconciliation")
    return ["srun", f"--jobid={PARENT}", "--nodes=1", "--ntasks=1", "--ntasks-per-node=1", "--exclusive",
            "--gres=dcu:8", "--mem=224000M", "--immediate=60", "--kill-on-bad-exit=1", f"--time={MINUTES}",
            f"--nodelist={node}", f"--job-name={label}", f"--output={destination}/worker.stdout",
            f"--error={destination}/worker.stderr", sys.executable, "-B", str(Path(__file__).resolve()), "worker",
            str(project), node, str(stop), str(dataset), str(destination), str(previous or "")]


def worker(project, node, stop, dataset, destination, previous):
    if (os.environ.get("SLURM_JOB_ID") != PARENT or not os.environ.get("SLURM_STEP_ID", "").isdecimal()
            or os.environ.get("SLURMD_NODENAME") != node):
        raise ValueError("Formal worker requires the admitted numbered Slurm step")
    m01.worker(destination, project, 1, "127.0.0.1", HORIZON, PORT + stop // LEG,
               previous, dataset, learning_rate=RATE)


def close_leg(destination, stop):
    observed = read(destination / "submission.json")
    state = successful_step(observed["step"])
    checkpoint = dict(m01.checkpoints(destination, 8))[stop]
    metadata = read(checkpoint / "trainer_state.json")
    if (metadata["max_steps"] != HORIZON or metadata["global_step"] != stop
            or metadata.get("train_batch_size") not in (None, 1)):
        raise ValueError("Real saved optimizer schedule or step differs")
    expected_steps = list(range(stop - LEG + 1, stop + 1))
    witnesses = {}
    for rank in range(8):
        path = destination / f"art02-rank-{rank}-exposure.json"
        witness = read(path)
        if (witness["rank"] != rank or witness["optimizer_updates"] != expected_steps
                or witness["microbatch_rows_per_step"] != [16] * LEG):
            raise ValueError("Incomplete effective batch evidence")
        witnesses[path.name] = digest(path)
    m01.finalize(destination, stop, checkpoint)
    result = {"step": observed["step"], "accounting": state, "first_update": expected_steps[0], "last_update": stop,
              "horizon": HORIZON, "data_manifest_sha256": DATA_SHA, "actual_exposures": LEG * BATCH,
              "checkpoint": str(checkpoint), "checkpoint_sha256": {
                  name: digest(checkpoint / name) for name in checkpoint_members()},
              "rank_exposure_sha256": witnesses}
    write(destination / "formal-leg-result.json", result)
    return result


def execute_leg(project, node, stop, action):
    run = project / RUN
    dataset = fixed_data(project)
    prior = prior_checkpoint(run, stop)
    destination = run / f"leg-{stop:03}"
    validate_node(node)
    argv = argv_for(project, node, dataset, destination, stop, prior)
    scope = {"first_update": stop - LEG + 1, "last_update": stop, "optimizer_horizon": HORIZON,
             "expected_row_exposures": LEG * BATCH, "node": node, "argv": argv}
    if action == "render":
        return scope
    destination.mkdir(parents=True)
    write(destination / "formal-schedule.json", {"optimizer_horizon": HORIZON, "start": stop - LEG,
                                                  "updates": stop, "learning_rate": RATE})
    write(destination / "launch-intent.json", scope)
    write(destination / "workbench.json", {
        "schema": 1, "title": "ART02 图形方位与计数", "model": "Qwen3-VL-8B-Instruct",
        "method": "原图与镜像配对监督微调", "target_steps": stop,
        "dataset": {"name": "ART02", "version": "geometry-grounding-mirror-v1", "train": 12800, "dev": 1024,
                    "manifest": str(dataset / "data/data.json")},
        "metrics": {"path": "loss.jsonl", "format": "jsonl"},
        "script": Path(__file__).resolve().relative_to(project).as_posix(),
        "repo_script": "tools/vlm_long_training/art02_grounding_formal_v1/train_formal_one_node.py"})
    subprocess.run(argv, check=True, env={**os.environ, "TZ": "UTC", "LC_ALL": "C"})
    return close_leg(destination, stop)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("render", "launch", "advance", "worker"))
    parser.add_argument("project", type=Path)
    parser.add_argument("node")
    parser.add_argument("stop", choices=range(LEG, HORIZON + 1, LEG), type=int)
    parser.add_argument("worker_args", nargs="*")
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    if args.action == "worker":
        dataset, destination, previous = args.worker_args
        worker(project, args.node, args.stop, Path(dataset), Path(destination), previous)
    elif args.worker_args:
        parser.error("Only the native worker accepts appended stage paths")
    else:
        for stop in range(args.stop, (HORIZON if args.action == "advance" else args.stop) + 1, LEG):
            result = execute_leg(project, args.node, stop, args.action)
            print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
