"""Build and run an M01 Qwen public-data baseline recipe through Slurm."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from cluster_node_heartbeat import write_snapshot
from cluster_workbench_training import register
from prepare_m01_textvqa import file_hash, shared
from run_training_flow import run_flow


PYTHON = sys.executable
TOOLS = Path(__file__).resolve().parent
APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
FORWARD = ("--model_type", "qwen3_vl", "--template", "qwen3_vl", "--torch_dtype", "bfloat16", "--tuner_type", "lora",
    "--target_modules", "all-linear", "--lora_rank", "16", "--lora_alpha", "32", "--lora_dropout", "0.05",
    "--freeze_vit", "true", "--freeze_aligner", "true", "--gradient_checkpointing", "true",
    "--attn_impl", "sdpa", "--max_length", "4096",
    "--max_pixels", "262144", "--per_device_train_batch_size", "1", "--learning_rate", "1e-4", "--warmup_ratio", "0.03",
    "--optim", "adamw_torch", "--adam_beta1", "0.9", "--adam_beta2", "0.95", "--adam_epsilon", "1e-8",
    "--weight_decay", "0.1", "--lr_scheduler_type", "cosine", "--split_dataset_ratio", "0", "--seed", "42",
    "--data_seed", "42", "--packing", "false", "--report_to", "none", "--add_version", "false",
    "--average_tokens_across_devices", "true", "--logging_steps", "1", "--save_only_model", "false")


def scheduler(*args):
    return subprocess.check_output(args, text=True, timeout=15).splitlines()


def checkpoints(run, ranks):
    prefix = "checkpoint-"
    for path in (run / "model-output").glob(prefix + "*"):
        number = path.name[len(prefix):]
        if not number.isdecimal():
            continue
        if not all((path / name).is_file() and (path / name).stat().st_size > 0 for name in (
                "adapter_model.safetensors", "adapter_config.json", "trainer_state.json", "optimizer.pt", "scheduler.pt",
                *(f"rng_state_{rank}.pth" for rank in range(ranks)))):
            continue
        step = json.loads((path / "trainer_state.json").read_bytes())["global_step"]
        if step == int(number):
            yield step, path


def commands(args):
    own = [PYTHON, "-B", str(Path(__file__).resolve())]
    base = [str(args.run), str(args.project), args.parent, ",".join(args.nodes), str(args.steps), str(args.minutes), str(args.port)]
    data = [PYTHON, "-B", str(TOOLS / "prepare_m01_textvqa.py"), "--output", str(args.run / "data"), "--cache", str(args.cache)]
    if args.ca_file:
        data.extend(["--ca-file", str(args.ca_file)])
    return {"schema": 1, "stages": [
        {"name": "data", "does": "下载并校验 TextVQA，按官方划分生成 Swift JSONL",
         "entry": data[2], "command": data, "outputs": ["data/data.json", "data/train.jsonl", "data/dev.jsonl"]},
        {"name": "preflight", "does": "在目标登录节点核验冻结输入、运行时路径和指定节点是否属于父分配",
         "entry": own[2], "command": [*own, "preflight", *base[:4]], "outputs": ["preflight.json"],
         "remaining": "当前检查登录环境和节点名单，目标设备、容器库及首个真实 batch 待在试训核对"},
        {"name": "smoke", "does": "在相同节点和分布式入口完成两步真实优化器更新并读回检查点",
         "entry": own[2], "command": [*own, "smoke", *base[:4], base[5], base[6]],
         "outputs": ["smoke/train-result.json", "smoke/loss.jsonl", "smoke/parameter-update.json"]},
        {"name": "train", "does": "提交指定节点上的 Swift LoRA SFT，等候终态并核对最终检查点",
         "entry": own[2], "command": [*own, "train", *base],
         "outputs": ["submission.json", "train-result.json", "loss.jsonl", "parameter-update.json"]},
    ]}


def check_data(run):
    ready = json.loads((run / "data/data.json").read_bytes())
    for split in ("train", "dev"):
        path = run / f"data/{split}.jsonl"
        if file_hash(path) != ready["jsonl_sha256"][split] or ready["rows"][split] <= 0:
            raise ValueError(f"{split} 数据与准备回执不一致")
        with path.open(encoding="utf-8") as stream:
            first = json.loads(stream.readline())
        image, = first["images"]
        if not Path(image).resolve().is_relative_to((run / "data/images").resolve(strict=True)) or not Path(image).is_file():
            raise ValueError(f"{split} 未解析到共享目录下的实际图片")
    return ready


def runtime_paths(project):
    results = project / "results"
    return (
        results / "training-qwen-original-public-model-v1/model",
        results / "training-vlm-swift-offline-runtime-v1",
        results / "training-minicpm-hygon-processor-r2/cpu/runtime-site",
        results / "training-qwen-vision014-CPU-v2/vision",
        results / "training-qwen-a68952c-swift-initial-CPU-v1/framework",
        project / "containers/dtk26-sandbox-r1",
    )


def check_allocation(parent, nodes):
    members = set(scheduler("scontrol", "show", "hostnames", _parent_node_list(parent)))
    if not set(nodes) <= members:
        raise ValueError("指定节点不属于该 Slurm 分配")


def finalize(run, step, checkpoint):
    saved = json.loads((run / "submission.json").read_bytes())
    update = json.loads((run / "parameter-update.json").read_bytes())
    if update["to_step"] != step or update["from_step"] >= step or update["before"] == update["after"]:
        raise ValueError("训练未核验实际 LoRA 更新")
    write_snapshot(run / "train-result.json",
                   {"step": step, "checkpoint": str(checkpoint), "slurm": saved["step"], "parameter_update": update})


def preflight(run, project, parent, nodes):
    ready = check_data(run)
    paths = runtime_paths(project)
    model = paths[0]
    for path in (*paths, Path(APPTAINER), model / "config.json", TOOLS / "m01_training_log.py",
                 TOOLS / "vlm_long_training/progress.py"):
        if not path.exists():
            raise FileNotFoundError(str(path))
    check_allocation(parent, nodes)
    # Target runtime execution and trainable parameter checks are part of the device smoke test.
    write_snapshot(run / "preflight.json", {"parent": parent, "nodes": nodes, "data": ready["jsonl_sha256"],
                   "apptainer": scheduler(APPTAINER, "--version"), "model_config_sha256": file_hash(model / "config.json"),
                   "kind": "login_checks", "device_checks_run": False})


def train(run, project, parent, nodes, total_steps, minutes, port, *, data_run=None):
    data_run = run if data_run is None else data_run
    ready = check_data(data_run)
    recovered = max(checkpoints(run, len(nodes) * 8), default=(0, None))
    if recovered[0] == total_steps and all((run / name).is_file() for name in (
            "submission.json", "loss.jsonl", "parameter-update.json")):
        # The worker records its exact scheduler identity. Final checkpoint alone cannot prove a good exit.
        saved = json.loads((run / "submission.json").read_bytes())
        rows = scheduler("sacct", "-nP", "-j", saved["step"], "-o", "JobIDRaw,State,ExitCode")
        if any(row.strip().split("|")[:3] == [saved["step"], "COMPLETED", "0:0"] for row in rows):
            finalize(run, total_steps, recovered[1])
            return
    check_allocation(parent, nodes)
    label = "m01-" + data_run.name + ("-smoke" if run != data_run else "")
    step_lines = scheduler("scontrol", "show", "step", "-o", parent)
    if any(f"Name={label}" in row.split() and "State=RUNNING" in row.split() for row in step_lines):
        raise ValueError(f"同名 Slurm 步骤仍在运行：{label}")
    if (run / "submission.json").is_file():
        saved = json.loads((run / "submission.json").read_bytes())
        previous = run / ("submission-" + saved["step"] + ".json")
        (run / "submission.json").replace(previous)
    write_snapshot(run / "workbench.json", {"schema": 1, "title": "M01 街景文字 · Qwen LoRA",
        "model": "Qwen3-VL-8B-Instruct", "method": "答案 SFT", "target_steps": total_steps,
        "dataset": {"name": "TextVQA", "version": "0.5.1", **ready["rows"], "manifest": str(data_run / "data/data.json")},
        "metrics": {"path": "loss.jsonl", "format": "jsonl"}, "script": Path(__file__).resolve().relative_to(project).as_posix(),
        "repo_script": "tools/m01_training.py"})
    subprocess.run(["srun", f"--jobid={parent}", f"--job-name={label}", f"--nodes={len(nodes)}", f"--ntasks={len(nodes)}",
                    "--ntasks-per-node=1", "--gres=dcu:8", "--mem=224000M", "--exclusive",
                    "--kill-on-bad-exit=1", "--immediate=60", f"--time={minutes}", f"--nodelist={','.join(nodes)}",
                    PYTHON, "-B", str(Path(__file__).resolve()), "worker", str(run), str(project), str(len(nodes)),
                    nodes[0], str(total_steps), str(port), str(recovered[1] or ""), str(data_run)], check=True)
    verified = dict(checkpoints(run, len(nodes) * 8))
    if total_steps not in verified or not (run / "submission.json").is_file() or not (run / "loss.jsonl").is_file():
        raise ValueError("Slurm 返回成功，但缺少目标步检查点、训练日志或作业回执")
    finalize(run, total_steps, verified[total_steps])


def _parent_node_list(parent):
    line, = scheduler("scontrol", "show", "job", "-o", parent)
    from collect_cluster_workbench_slurm import fields
    item = fields(line)
    if item.get("State", item.get("JobState")) != "RUNNING" or not item["UserId"].endswith(f"({os.getuid()})"):
        raise ValueError("Slurm 父分配不属于当前用户或未运行")
    return item["NodeList"]


def static_swift(command, port):
    if command[:6] != ["python3", "-B", "-m", "swift.cli.main", "sft", "--model_type"]:
        raise ValueError("Unexpected original M01 Swift dispatch")
    return ["python3", "-B", "-m", "torch.distributed.run", "--rdzv-backend=static",
            "--nnodes=1", "--nproc-per-node=8", "--master-addr=127.0.0.1", f"--master-port={port}",
            "--node-rank=0", "--rdzv-conf=timeout=60", "--max-restarts=0",
            "/swift-runtime/site/swift/cli/sft.py", *command[5:],
            "--truncation_strategy", "delete", "--strict", "true", "--logging_nan_inf_filter", "false"]


def worker(run, project, nodes, master, total_steps, port, resume, data_run, *, learning_rate=None):
    rank = int(os.environ["SLURM_NODEID"])
    if os.environ.get("SLURM_STEP_NODELIST"):
        roster = scheduler("scontrol", "show", "hostnames", os.environ["SLURM_STEP_NODELIST"])
        if len(roster) != nodes:
            raise ValueError("Slurm 实际节点数与训练规模不符")
        master = roster[0]
    if rank == 0:
        from collect_cluster_workbench_slurm import fields, read
        handle = os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"]
        found = [fields(row) for row in read("scontrol", "show", "step", "-o", handle)]
        record, = [row for row in found if row.get("StepId") == handle]
        if record.get("State") != "RUNNING" or not record.get("StartTime") or not record.get("Name"):
            raise ValueError("Expected the exact running Slurm step with a registered name and start time")
        write_snapshot(run / "submission.json", {"step": handle, "started": record["StartTime"]})
        register(project, run.relative_to(project).as_posix(), handle, record["Name"], record["StartTime"])
    model, swift, processor, vision, framework, sandbox = runtime_paths(project)
    home = run / "cache" / f"node-{rank}"
    home.mkdir(parents=True, exist_ok=True)
    for directory in (home / "miopen-db", home / "miopen-kernels", home / "xdg"):
        directory.mkdir(exist_ok=True)
    env = {"NNODES": str(nodes), "NODE_RANK": str(rank), "NPROC_PER_NODE": "8", "MASTER_ADDR": master,
           "MASTER_PORT": str(port), "TRAINING_FLOW_DIR": str(run), "M01_WORLD_SIZE": str(nodes * 8),
           "HOME": str(home), "HF_HOME": str(home),
           "MIOPEN_USER_DB_PATH": str(home / "miopen-db"), "MIOPEN_CUSTOM_CACHE_DIR": str(home / "miopen-kernels"),
           "XDG_CACHE_HOME": str(home / "xdg"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "PYTHONPATH": f"/vision:/processor:/swift-runtime/site:{framework}:{TOOLS}", "PYTHONNOUSERSITE": "1", "OMP_NUM_THREADS": "2"}
    interval = min(100, total_steps)
    cmd = ["python3", "-B", "-m", "swift.cli.main", "sft", *FORWARD, "--model", str(model),
           "--dataset", str(data_run / "data/train.jsonl"), "--val_dataset", str(data_run / "data/dev.jsonl"),
           "--output_dir", str(run / "model-output"), "--max_steps", str(total_steps),
           "--gradient_accumulation_steps", {1: "4", 8: "2", 16: "1"}[nodes],
           "--save_strategy", "steps", "--save_steps", str(interval), "--eval_steps", str(interval), "--save_total_limit", "3",
           "--external_plugins", str(TOOLS / "m01_training_log.py"), "--callbacks", "m01_progress"]
    if learning_rate is not None:
        cmd[cmd.index("--learning_rate") + 1] = str(learning_rate)
    pilot = run / "validation-schedule.json"
    if pilot.is_file():
        check = json.loads(pilot.read_bytes())
        if (nodes != 1 or check["optimizer_horizon"] != total_steps or check["learning_rate"] != learning_rate
                or type(check["updates"]) is not int or not 0 < check["updates"] <= 5 < total_steps or resume):
            raise ValueError("Schedule validation differs from the staged one-node pilot")
        cmd[cmd.index("--gradient_accumulation_steps") + 1] = "16"
        env["M01_VALIDATION_SCHEDULE"] = json.dumps(check)
        env["MASTER_ADDR"] = "127.0.0.1"
        cmd = static_swift(cmd, port)
    formal = run / "formal-schedule.json"
    if formal.is_file():
        if pilot.is_file():
            raise ValueError("A formal leg cannot share the short qualification schedule")
        check = json.loads(formal.read_bytes())
        if (nodes != 1 or total_steps != 640 or check["optimizer_horizon"] != total_steps
                or check["learning_rate"] != learning_rate or learning_rate != 0.00005
                or check["updates"] - check["start"] != 80
                or check["start"] % 80 or not 0 <= check["start"] < check["updates"] <= 640
                or bool(resume) != bool(check["start"])):
            raise ValueError("Formal ART02 schedule, leg boundary or resume state differs")
        for option, value in (("--gradient_accumulation_steps", "16"), ("--save_steps", "80"), ("--eval_steps", "80")):
            cmd[cmd.index(option) + 1] = value
        env["M01_VALIDATION_SCHEDULE"] = json.dumps(check)
        env["MASTER_ADDR"] = "127.0.0.1"
        cmd = static_swift(cmd, port)
    if resume:
        cmd.extend(["--resume_from_checkpoint", resume])
    binds = [f"{run}:{run}", f"{TOOLS}:{TOOLS}:ro", f"{model}:{model}:ro", f"{swift}:/swift-runtime:ro",
             f"{processor}:/processor:ro", f"{vision}:/vision:ro", f"{framework}:{framework}:ro", "/opt/hyhal:/opt/hyhal:ro"]
    if run != data_run:
        binds.append(f"{data_run / 'data'}:{data_run / 'data'}:ro")
    if formal.is_file() and resume:
        source_checkpoint = Path(resume).resolve(strict=True)
        if not source_checkpoint.is_relative_to(run.parent.resolve()) or source_checkpoint.is_relative_to(run):
            raise ValueError("Restore only from a previous original ART02 leg")
        binds.append(f"{source_checkpoint}:{source_checkpoint}:ro")
    body = "set -e; source /opt/dtk/env.sh; exec " + shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *cmd])
    os.execv(APPTAINER, [APPTAINER, "exec", "--rocm", "--no-home", "--bind", ",".join(binds), str(sandbox), "/bin/bash", "-c", body])


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "preflight":
        _, _, run, project, parent, nodes = sys.argv
        preflight(Path(run), Path(project), parent, nodes.split(","))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _, _, run, project, nodes, master, steps, port, resume, data_run = sys.argv
        worker(Path(run), Path(project), int(nodes), master, int(steps), int(port), resume, Path(data_run))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        _, _, run, project, parent, nodes, minutes, port = sys.argv
        root = Path(run)
        smoke = root / "smoke"
        smoke.mkdir(exist_ok=True)
        train(smoke, Path(project), parent, nodes.split(","), 2, min(90, int(minutes)), int(port), data_run=root)
        return
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        _, _, run, project, parent, nodes, steps, minutes, port = sys.argv
        train(Path(run), Path(project), parent, nodes.split(","), int(steps), int(minutes), int(port))
        return
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--nodes", nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=960)
    parser.add_argument("--minutes", type=int, default=720)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--ca-file", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    import re
    if (not re.fullmatch(r"[0-9]+", args.parent) or len(args.nodes) not in {1, 8, 16}
            or len(set(args.nodes)) != len(args.nodes) or not all(re.fullmatch(r"[A-Za-z0-9-]+", n) for n in args.nodes)
            or not 0 < args.steps or not 1 <= args.minutes <= 1440 or not 1024 <= args.port <= 65535
            or not re.fullmatch(r"[A-Za-z0-9-]{1,60}", args.run.name)):
        parser.error("需要 1 台试训或 8/16 台长训的有效节点、正步数、独立端口与目录名")
    for name in ("run", "project", "cache"):
        setattr(args, name, getattr(args, name).resolve())
    plan = commands(args)
    if not args.execute:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    import fcntl
    args.run.mkdir(parents=True, exist_ok=True)
    shared(args.run)
    if not args.run.is_relative_to(args.project) or not Path(__file__).resolve().is_relative_to(args.project):
        parser.error("训练输出和代码需要位于共享项目根下，便于注册看板")
    with (args.run / ".flow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.exit(0 if run_flow(args.run, plan) else 1)


if __name__ == "__main__":
    main()
