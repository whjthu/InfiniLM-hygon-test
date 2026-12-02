"""Bind smoke, pilot and production SDXL training to independent Slurm steps."""

from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from time import monotonic, sleep

from checkpoint import verify
from data import digest, rows, write

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(TOOLS))
from cluster_workbench_training import register
from collect_cluster_workbench_slurm import fields, read
from m01_training import _parent_node_list
from run_training_flow import run_flow
from training_pipeline_contracts import need_shared_storage
from tuning_queue import user_held_nodes


PIPE = "results/sdxl-official-pipeline18-verify-77973a00e2004b8cb79c38cce05b6eb9"
PIPE_MANIFEST = "b0a2515ad9a6422d83991788f6af7749bc50812ad0b4e028e52b86350c519175"
RUNTIME = "results/training-t06-sdxl-runtime-v1"
APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
SOURCE_FILES = ("data.py", "checkpoint.py", "worker.py", "launch.py")
PROVIDERS = {
    "diffusers": "27b79203d8e25aa693aefceed1a03838b51cfe6359317e16cb50e941a79e2ac9",
    "transformers": "135ddabaeed9a78e2a40f5fd5ec948361b59650c96ce9222cba011826ee17632",
}


def binding(args):
    n = len(args.nodes)
    node_counts = {"long": {8, 16}, "pilot": {2}, "smoke": {1, 2}}
    if (n not in node_counts[args.scope] or n != len(set(args.nodes))
            or not all(re.fullmatch(r"[A-Za-z0-9-]+", node) for node in args.nodes)
            or not re.fullmatch(r"[0-9]+", args.parent) or not re.fullmatch(r"[a-z0-9-]{1,48}", args.run.name)):
        raise ValueError("Expected unique nodes for the selected training scope")
    if not (1024 <= args.port <= 65535 and 1 <= args.minutes <= 2880
            and 1 <= args.save_steps <= args.stop_after <= args.steps
            and 0 < args.learning_rate <= 1e-3 and 0 <= args.seed < 2**31):
        raise ValueError("Invalid fixed training budget")
    if (args.scope == "long" and args.steps < 80 or args.scope == "smoke" and args.steps > 25
            or args.scope == "pilot" and not 40 <= args.steps <= 160):
        raise ValueError("Smoke, pilot and production training have separate step budgets")
    resolution = getattr(args, "resolution", 256)
    if resolution not in {256, 512}:
        raise ValueError("SDXL training resolution must be 256 or 512 pixels")
    if not re.fullmatch(r"[a-f0-9]{64}", args.manifest_sha):
        raise ValueError("Expected frozen real dataset SHA")
    if not math.isfinite(args.foreground_weight) or not 1 < args.foreground_weight <= 4:
        raise ValueError("Foreground weight must be greater than 1 and at most 4")
    if args.reference_initial_adapter and not re.fullmatch(r"[a-f0-9]{64}", args.reference_initial_adapter):
        raise ValueError("Expected exact reference initial adapter SHA256")
    project, run = args.project.resolve(), args.run.resolve()
    if not run.is_relative_to(project) or not HERE.is_relative_to(project):
        raise ValueError("Training code and output must be in the shared checkout")
    return dict(run=str(run), project=str(project), scope=args.scope, data_root=str(args.data_root.resolve()),
                manifest=str(args.manifest.resolve()), manifest_sha=args.manifest_sha, nodes=args.nodes, parent=args.parent,
                steps=args.steps, stop_after=args.stop_after, minutes=args.minutes, port=args.port, seed=args.seed,
                learning_rate=args.learning_rate, save_steps=args.save_steps, resolution=resolution,
                objective=args.objective, foreground_weight=args.foreground_weight,
                reference_initial_adapter=args.reference_initial_adapter,
                batch=n*8 if args.scope == "smoke" else 128,
                weights=str(project / PIPE / "pipeline"), weights_manifest_sha=PIPE_MANIFEST,
                admitted=str(run / "data.json"), resume=str(args.resume.resolve()) if args.resume else None,
                code_sha256={name: digest(HERE / name) for name in SOURCE_FILES})


def preflight(job):
    run, project, model = map(Path, (job["run"], job["project"], job["weights"]))
    need_shared_storage(run)
    need_shared_storage(Path(job["data_root"]))
    if set(job["nodes"]) & user_held_nodes(project):
        raise ValueError("User or InfiniOps reserved nodes are excluded")
    members = set(read("scontrol", "show", "hostnames", _parent_node_list(job["parent"])))
    if not set(job["nodes"]) <= members:
        raise ValueError("Requested nodes are outside the exact owned parent")
    manifest = project / PIPE / "source/pipeline.json"
    if digest(manifest) != PIPE_MANIFEST:
        raise ValueError("Official SDXL manifest changed")
    closure = json.loads(manifest.read_bytes())
    actual = {p.relative_to(model).as_posix() for p in model.rglob("*") if not p.is_dir() or p.is_symlink()}
    if actual != closure.keys() or len(actual) != 18:
        raise ValueError("Official pipeline closure differs")
    for name, pin in closure.items():
        path = model / name
        if path.is_symlink() or path.stat().st_size != pin["bytes"] or digest(path) != pin["SHA256"]:
            raise ValueError(f"Official SDXL bytes changed: {name}")
    for name, sha in PROVIDERS.items():
        if digest(project / RUNTIME / "site" / name / "__init__.py") != sha:
            raise ValueError(f"Qualified runtime import source changed: {name}")
    if not Path(APPTAINER).is_file() or not (project / "containers/dtk26-sandbox-r1").exists():
        raise ValueError("Expected pinned target DTK and Apptainer locations")
    data_path = Path(job["admitted"])
    input_data = json.loads(data_path.read_bytes())
    if input_data["scope"] != job["scope"] or len(input_data["train"]) < job["batch"]:
        raise ValueError("Data and sample batch differ from frozen rule")
    job["admitted_sha"] = digest(data_path)
    write(run / "device-config.json", job)
    write(run / "preflight.json", dict(scope=job["scope"], resources=job["nodes"], parent=job["parent"],
                                      model_members=len(closure), model_manifest_sha256=PIPE_MANIFEST,
                                      data_sha256=job["admitted_sha"], device_preflight_ran=False))


def running_step(parent, label, job_id, step_id):
    if job_id != parent or not re.fullmatch(r"[0-9]+", step_id):
        raise ValueError("Expected a numbered SDXL step in the configured allocation")
    handle = f"{job_id}.{step_id}"
    records = [record for line in read("scontrol", "show", "step", "-o", handle)
               if (record := fields(line)).get("StepId") == handle]
    if len(records) != 1:
        raise ValueError(f"Expected one exact SDXL scheduler record for {handle}, got {len(records)}")
    record = records[0]
    if record.get("Name") != label or record.get("State") != "RUNNING" or not record.get("StartTime"):
        raise ValueError("Live SDXL scheduler identity differs")
    return record


def node(job, file):
    rank = int(os.environ["SLURM_NODEID"])
    nodes = read("scontrol", "show", "hostnames", os.environ["SLURM_STEP_NODELIST"])
    if set(nodes) != set(job["nodes"]) or len(nodes) != len(job["nodes"]):
        raise ValueError("Actual Slurm step nodes differ from plan")
    run, project = map(Path, (job["run"], job["project"]))
    if rank == 0:
        record = running_step(job["parent"], "sdxl-long-" + run.name, os.environ["SLURM_JOB_ID"], os.environ["SLURM_STEP_ID"])
        exact, started, name = record["StepId"], record["StartTime"], record["Name"]
        with (run / "submission.json").open("x", encoding="utf-8", newline="\n") as receipt:
            json.dump(dict(step=exact, started=started, name=name), receipt)
            receipt.write("\n")
        register(project, run.relative_to(project).as_posix(), exact, name, started)
    cache = run / "runtime-cache" / f"node-{rank}"
    for name in ("miopen-db", "miopen-kernels", "xdg", "tmp", "triton", "torchinductor", "cuda-cache"):
        (cache / name).mkdir(parents=True, exist_ok=True)
    bind = [f"{project}:{project}", f"{job['weights']}:{job['weights']}:ro", f"{job['data_root']}:{job['data_root']}:ro",
            f"{project/RUNTIME}:/training-runtime:ro", "/opt/hyhal:/opt/hyhal:ro"]
    env = dict(PYTHONPATH="/training-runtime/site", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HOME=str(cache), XDG_CACHE_HOME=str(cache / "xdg"),
               MIOPEN_USER_DB_PATH=str(cache / "miopen-db"), MIOPEN_CUSTOM_CACHE_DIR=str(cache / "miopen-kernels"),
               TMPDIR=str(cache / "tmp"), TRITON_CACHE_DIR=str(cache / "triton"),
               TORCHINDUCTOR_CACHE_DIR=str(cache / "torchinductor"), CUDA_CACHE_PATH=str(cache / "cuda-cache"),
               OMP_NUM_THREADS=str(max(1, min(4, len(os.sched_getaffinity(0)) // 8))))
    args = ["/usr/bin/python3", "-B", "-m", "torch.distributed.run", "--nnodes", str(len(nodes)), "--nproc_per_node", "8",
            "--node_rank", str(rank), "--master_addr", nodes[0], "--master_port", str(job["port"]),
            str(HERE / "worker.py"), str(file), str(run)]
    body = "set -e; source /opt/dtk/env.sh; exec " + shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *args])
    os.execv(APPTAINER, [APPTAINER, "exec", "--rocm", "--no-home", "--bind", ",".join(bind),
                        str(project / "containers/dtk26-sandbox-r1"), "/bin/bash", "-c", body])


def original_terminal(receipt, require_success=True):
    terminals = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED"}
    deadline = monotonic() + 60
    while True:
        rows = [row.split("|") for row in read("sacct", "-nP", "-j", receipt["step"],
                                              "-o", "JobIDRaw,JobName%110,State%32,ExitCode,Start")]
        selected = [row for row in rows if len(row) == 5 and (row[0], row[1], row[4]) ==
                    (receipt["step"], receipt["name"], receipt["started"])]
        if len(selected) > 1:
            raise ValueError("Ambiguous terminal accounting for the exact SDXL step")
        if selected:
            row = selected[0]
            state = row[2].split()
            if state and state[0].rstrip("+") in terminals:
                if require_success and row[2:4] != ["COMPLETED", "0:0"]:
                    raise ValueError("The exact SDXL step ended unsuccessfully")
                return row
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise ValueError("Exact scheduled SDXL step is missing terminal accounting after 60 seconds")
        sleep(min(2, remaining))


def run_train(job, file):
    run, project = map(Path, (job["run"], job["project"]))
    need_shared_storage(run)
    label = "sdxl-long-" + run.name
    if any(fields(line).get("Name") == label for line in read("scontrol", "show", "step", "-o", job["parent"])):
        raise ValueError("Original SDXL label exists, inspect the exact run")
    start = 0
    if job["resume"]:
        resume = Path(job["resume"]).resolve(strict=True)
        project_scope = resume.is_relative_to(project) and not resume.is_relative_to(run)
        if not project_scope:
            raise ValueError("Resume from a different actual attempt under the same project")
        parent = resume.parent
        original_terminal(json.loads((parent / "submission.json").read_bytes()), require_success=False)
        previous = verify(resume)
        start = previous["step"]
        if start >= job["stop_after"] or previous["world"] != len(job["nodes"])*8:
            raise ValueError("Resume step and actual world not compatible")
    inputs = json.loads(Path(job["admitted"]).read_bytes())
    with (run / "launch-intent.json").open("x", encoding="utf-8") as out:
        json.dump(dict(label=label, nodes=job["nodes"], configuration_sha256=digest(file)), out)
    write(run / "workbench.json", dict(schema=1, title="SDXL 图文 LoRA DDP", model="SDXL 1.0",
                                      method=("UNet Attention LoRA · 前景加权 MSE"
                                              if job.get("objective") == "foreground-weighted-mse"
                                              else "UNet Attention LoRA · 原 MSE"), target_steps=job["steps"],
                                      dataset=dict(name="冻结合法图文数据", **{s: v["rows"] for s, v in inputs["counts"].items()},
                                                   manifest=job["admitted"], sha256=job["admitted_sha"]),
                                      metrics=dict(path="loss.jsonl", format="jsonl"),
                                      script=(HERE / "worker.py").relative_to(project).as_posix(),
                                      repo_script="tools/sdxl_long_training/worker.py"))
    n = len(job["nodes"])
    subprocess.run(["srun", f"--jobid={job['parent']}", f"--nodes={n}", f"--ntasks={n}", "--ntasks-per-node=1",
                    "--gres=dcu:8", "--mem=224000M", "--exclusive", "--immediate=60",
                    "--kill-on-bad-exit=1", f"--time={job['minutes']}", f"--job-name={label}",
                    "--nodelist=" + ",".join(job["nodes"]), sys.executable, "-B", str(Path(__file__).resolve()),
                    "stage", "node", str(file)], check=True)
    result = json.loads((run / "worker-result.json").read_bytes())
    receipt = json.loads((run / "submission.json").read_bytes())
    terminal = original_terminal(receipt)
    checkpoint = Path(result["checkpoint"]).resolve(strict=True)
    log = [row for row in rows(run / "loss.jsonl") if "loss" in row]
    if (result["step"] != receipt["step"] or result["world"] != n*8 or not checkpoint.is_relative_to(run)
            or result["first_step"] != start or result["final_step"] != job["stop_after"]
            or result["actual_optimizer_updates"] != job["stop_after"] - start
            or [row["global_step"] for row in log] != list(range(start+1, job["stop_after"]+1))
            or not all(math.isfinite(row["loss"]) for row in log)):
        raise ValueError("Actual scheduler, checkpoints or loss coverage differ")
    verify(checkpoint, result["signature"])
    write(run / "result.json", {**result, "accounting": terminal, "loss_sha256": digest(run / "loss.jsonl")})


def planned(job, file):
    own = [sys.executable, "-B", str(Path(__file__).resolve()), "stage"]
    run = Path(job["run"])
    mask_args = ["--mask-required"] if job.get("objective") == "foreground-weighted-mse" else []
    return dict(schema=1, stages=[
        dict(name="data", does="校验共享盘真实图像、说明和 train/dev/test 划分",
             command=[sys.executable, "-B", str(HERE / "data.py"), job["data_root"], job["manifest"], str(run / "data.json"),
                      "--manifest-sha", job["manifest_sha"], "--scope", job["scope"], *mask_args], outputs=["data.json"]),
        dict(name="preflight", does="核对父资源、官方 SDXL 18 文件与真实输入",
             command=[*own, "preflight", str(file)], outputs=["preflight.json", "device-config.json"]),
        dict(name="train", does="原生 UNet LoRA 分布式训练、checkpoint 和真实终态检查",
             command=[*own, "train", str(run / "device-config.json")], outputs=["result.json", "loss.jsonl"])])


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    stage = commands.add_parser("stage")
    stage.add_argument("phase", choices=("preflight", "train", "node"))
    stage.add_argument("file", type=Path)
    for mode in ("plan", "execute"):
        cfg = commands.add_parser(mode)
        for key in ("project", "run", "data_root", "manifest"):
            cfg.add_argument(key, type=Path)
        cfg.add_argument("--manifest-sha", required=True)
        cfg.add_argument("--parent", required=True)
        cfg.add_argument("--nodes", nargs="+", required=True)
        cfg.add_argument("--scope", choices=("smoke", "pilot", "long"), required=True)
        cfg.add_argument("--port", type=int, required=True)
        cfg.add_argument("--minutes", type=int, required=True)
        cfg.add_argument("--steps", type=int, required=True)
        cfg.add_argument("--stop-after", type=int)
        cfg.add_argument("--save-steps", type=int, required=True)
        cfg.add_argument("--seed", type=int, default=20260911)
        cfg.add_argument("--learning-rate", type=float, default=1e-4)
        cfg.add_argument("--resolution", type=int, choices=(256, 512), default=256)
        cfg.add_argument("--objective", choices=("native-mse", "foreground-weighted-mse"), default="native-mse")
        cfg.add_argument("--foreground-weight", type=float, default=2.0)
        cfg.add_argument("--reference-initial-adapter")
        cfg.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.action == "stage":
        file = args.file.resolve(strict=True)
        job = json.loads(file.read_bytes())
        for name in SOURCE_FILES:
            if digest(HERE / name) != job["code_sha256"][name]:
                raise ValueError("Frozen SDXL source bytes changed")
        if args.phase == "preflight":
            preflight(job)
        elif args.phase == "node":
            node(job, file)
        else:
            run_train(job, file)
        return 0
    if args.stop_after is None:
        args.stop_after = args.steps
    job = binding(args)
    run = Path(job["run"])
    spec = run / "config.json"
    program = planned(job, spec)
    if args.action == "plan":
        print(json.dumps(dict(config=job, flow=program), ensure_ascii=False, allow_nan=False))
        return 0
    run.mkdir(parents=True, exist_ok=True)
    need_shared_storage(run)
    need_shared_storage(Path(job["data_root"]))
    import fcntl
    with (run / ".flow.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if spec.is_file():
            if json.loads(spec.read_bytes()) != job:
                raise ValueError("Original configuration changed")
        else:
            write(spec, job)
        return 0 if run_flow(run, program) else 1


if __name__ == "__main__":
    raise SystemExit(main())
