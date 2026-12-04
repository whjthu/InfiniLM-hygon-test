"""Plan, prepare and execute a pinned shared-filesystem VLM Swift SFT run."""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from time import monotonic, sleep

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cluster_node_heartbeat import write_snapshot
from cluster_workbench_training import register_current
from collect_cluster_workbench_slurm import fields
from m01_training import _parent_node_list, checkpoints, scheduler
from prepare_m01_textvqa import file_hash, shared
from run_training_flow import run_flow
from tuning_queue import user_held_nodes
from vlm_long_training import warm_start


REPO = HERE.parents[1]
MODELS = {
    "gemma": ("Gemma-3-4B-IT", "gemma3_vision", 768, "training-gemma-A100-first-updates-v2"),
    "internvl": ("InternVL3.5-8B-HF", "internvl", 1024, "training-internvl-A100-first-updates-v1"),
    "llava": ("LLaVA-OneVision-1.5-8B-Instruct", "llava_onevision1_5", 512, "training-llava-A100-first-updates-v1"),
}
FORWARD = {"--model_type", "--template", "--torch_dtype", "--tuner_type", "--target_modules", "--lora_rank",
           "--lora_alpha", "--lora_dropout", "--freeze_vit", "--freeze_aligner", "--gradient_checkpointing",
           "--attn_impl", "--max_length", "--max_pixels", "--per_device_train_batch_size", "--learning_rate",
           "--warmup_ratio", "--optim", "--adam_beta1", "--adam_beta2", "--adam_epsilon", "--weight_decay",
           "--lr_scheduler_type", "--split_dataset_ratio", "--seed", "--data_seed", "--packing", "--dataset_shuffle"}
STEP = re.compile(r"[0-9]+\.[0-9]+")
NODE = re.compile(r"[A-Za-z0-9-]+")
DATE_FORMAT = "JobIDRaw,State,ExitCode"
TERMINAL = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "TIMEOUT"}
ACCUMULATION_BY_NODES = {1: 4, 2: 8, 4: 4, 8: 2, 16: 1}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def launch_reference(model):
    return REPO / "code" / "bw1000" / MODELS[model][3] / "original-launch.json"


def forward(model):
    original = read(launch_reference(model))["command"]
    selected = {flag: original[index + 1] for index, flag in enumerate(original[:-1]) if flag in FORWARD}
    need(selected.get("--model_type") == MODELS[model][1] and selected.get("--freeze_vit") == "true",
         "Model type or frozen vision scope differs from the frozen original")
    return selected


def swift_argv(model, runtime, run, nodes, steps, lr, resume=None, checkpoint_interval=None, initializer=None):
    options = forward(model)
    need(options["--per_device_train_batch_size"] == "1", "The frozen layout requires one sample per device")
    interval = (96 if "training_continuous_dose" in runtime else min(100, steps)
                ) if checkpoint_interval is None else checkpoint_interval
    options.update({"--learning_rate": lr, "--model": str(runtime["model"]), "--dataset": str(run / "data/train.jsonl"),
                    "--val_dataset": str(run / "data/dev.jsonl"), "--output_dir": str(run / "model-output"),
                    "--max_steps": str(steps), "--gradient_accumulation_steps": str(ACCUMULATION_BY_NODES[nodes]),
                    "--packing": "false", "--save_strategy": "steps", "--save_steps": str(interval),
                    "--eval_strategy": "steps", "--eval_steps": str(interval), "--save_total_limit": "3",
                    "--average_tokens_across_devices": "true", "--logging_steps": "1", "--logging_nan_inf_filter": "false",
                    "--report_to": "none", "--add_version": "false", "--ignore_data_skip": "false",
                    "--save_only_model": "false", "--external_plugins": str(HERE / "progress.py"), "--callbacks": "vlm_long_progress"})
    if "training_max_length" in runtime:
        options["--max_length"] = str(runtime["training_max_length"])
        # Swift maps delete to a length exception; strict mode propagates it without replacing the row.
        options["--truncation_strategy"] = "delete"
        options["--strict"] = "true"
    if "training_continuous_dose" in runtime:
        need((model, nodes, steps, lr, interval, resume, initializer) == ("gemma", 2, 384, "5e-5", 96, None, None)
             and runtime["training_max_length"] == 640 and options["--data_seed"] == "42",
             "The exact GSM8K continuous dose requires its frozen fresh-start recipe")
        options["--external_plugins"] = str(HERE / "gemma_gsm8k_full_dose_progress.py")
        options["--callbacks"] = "gemma_gsm8k_full_dose"
    if resume:
        options["--resume_from_checkpoint"] = str(resume)
    elif initializer:
        options["--adapters"] = initializer["path"]
    return ["python3", "-B", str(runtime["swift_entry"]), "sft", *(item for pair in options.items() for item in pair)]


def runtime_at(project, path, *, optional_fields=()):
    config = read(path)
    fields = {"schema", "model", "container", "apptainer", "swift_entry", "pythonpath", "bind_ro", "pins"}
    need(fields <= config.keys() <= (fields | set(optional_fields)) and config["schema"] == 1,
         "Invalid runtime configuration")
    for key in ("model", "container", "apptainer", "swift_entry"):
        value = Path(config[key])
        need(value.is_absolute() and value.exists(), f"Missing runtime member {key}")
        config[key] = value.resolve()
    need(config["model"].is_dir() and config["swift_entry"].is_file(), "Model root and Swift entry are required")
    need(config["model"].is_relative_to(project) and config["swift_entry"].is_relative_to(project),
         "Model root and Swift entry must be on the shared project")
    need(isinstance(config["pythonpath"], list) and all(path.startswith("/") and ":" not in path
         for path in config["pythonpath"]), "PYTHONPATH must use absolute container paths")
    need(isinstance(config["bind_ro"], dict) and all(Path(k).is_absolute() and Path(k).exists()
         and p.startswith("/") for k, p in config["bind_ro"].items()), "Invalid read-only bind mappings")
    pins = config["pins"]
    need(isinstance(pins, dict) and str(config["swift_entry"]) in pins, "Pin the exact Swift entry bytes")
    model_config = config["model"] / "config.json"
    need(str(model_config) in pins, "Pin the model config")
    index = config["model"] / "model.safetensors.index.json"
    if index.is_file():
        members = set(read(index)["weight_map"].values())
        need(all(Path(name).name == name for name in members), "Invalid weight index shard path")
        needed = [index, *(config["model"] / name for name in members)]
    else:
        needed = [config["model"] / "model.safetensors"]
    need(all(str(member) in pins for member in needed), "Pin every exact weight shard")
    return config


def validate_runtime_bytes(runtime, project):
    for name, digest in runtime["pins"].items():
        path = Path(name).resolve(strict=True)
        need(path.is_relative_to(project) and re.fullmatch(r"[0-9a-f]{64}", digest) and file_hash(path) == digest,
             f"Runtime byte check failed for {path.name}")


def effective_context_limit(project, runtime):
    model_config = runtime["model"] / "config.json"
    config = read(model_config)
    text_config = config.get("text_config", config)
    limit = text_config.get("max_position_embeddings")
    if type(limit) is int:
        return limit
    proof = runtime.get("training_context_receipt")
    need(isinstance(proof, dict) and set(proof) == {"path", "sha256"},
         "Native model config omits the position limit; provide an exact provider receipt")
    receipt_path = Path(proof["path"]).resolve(strict=True)
    need(receipt_path.is_relative_to(project.resolve()) and file_hash(receipt_path) == proof["sha256"],
         "Native context provider receipt changed")
    receipt = read(receipt_path)
    model_type = text_config.get("model_type", config.get("model_type"))
    need(receipt.get("config_sha256") == file_hash(model_config)
         and receipt.get("model_type") == model_type
         and STEP.fullmatch(str(receipt.get("slurm_step", "")))
         and re.fullmatch(r"[0-9a-f]{64}", str(receipt.get("provider_sha256", ""))),
         "Native position limit receipt is not bound to the pinned model and provider")
    return receipt.get("max_position_embeddings")


def training_runtime(project, path, model, *, verify_weights):
    runtime = runtime_at(project, path, optional_fields=(
        "training_initializer", "training_max_length", "training_context_receipt", "training_continuous_dose",
        "isolated_training_view",
    ))
    if "isolated_training_view" in runtime:
        from isolated_training_mounts import training_view

        training_view(project, runtime)
    if "training_continuous_dose" in runtime:
        members = ("continuous_sft_batches.py", "gemma_gsm8k_full_dose_progress.py", "progress.py")
        pins = runtime["training_continuous_dose"]
        need(isinstance(pins, dict) and set(pins) == set(members)
             and all(re.fullmatch(r"[0-9a-f]{64}", str(pins[name])) and file_hash(HERE / name) == pins[name]
                     for name in members), "GSM8K continuous sampler or callback bytes changed")
    if "training_max_length" in runtime:
        model_limit = effective_context_limit(project, runtime)
        requested = runtime["training_max_length"]
        need(type(model_limit) is int and type(requested) is int and 0 < requested <= model_limit,
             "Training sequence length must fit the pinned model's native context")
    initializer = warm_start.resolve(project, runtime, forward(model), model, verify_weights=verify_weights)
    return runtime, initializer


def validate_dataset(model, run, project, nodes, steps, runtime=None):
    project = project.resolve()
    data = run / "data"
    digest_path = data / "data.json"
    ready = read(digest_path)
    need(ready["model_key"] == model, "Prepared data belongs to a different model")
    for split in ("train", "dev"):
        need(file_hash(data / f"{split}.jsonl") == ready["jsonl_sha256"][split], "Prepared JSONL changed")
    media = data / "media.json"
    need(file_hash(media) == ready["media_sha256"], "Media manifest changed")
    manifest = read(media)
    permitted = project
    if runtime is not None and "isolated_training_view" in runtime:
        from isolated_training_mounts import training_view

        permitted, _ = training_view(project, runtime)
    for name, item in manifest.items():
        path = Path(name).resolve(strict=True)
        need(path.is_relative_to(permitted) and file_hash(path) == item["sha256"],
             f"Shared media bytes or scope differ: {path.name}")
    batch = nodes * 8 * ACCUMULATION_BY_NODES[nodes]
    maximum = MODELS[model][2] * 128
    need(steps * batch <= maximum, "Training exposure exceeds the approved production data budget")
    return ready, file_hash(digest_path)


def accounting_record(step):
    need(STEP.fullmatch(step), "Existing Slurm handle is not a numbered step")
    rows = [line.strip().split("|") for line in scheduler("sacct", "-nP", "--duplicates", "-j", step, "-o", DATE_FORMAT)]
    match = [row for row in rows if len(row) == 3 and row[0] == step]
    need(len(match) <= 1, "Original Slurm outcome is ambiguous")
    if not match:
        return None
    status = match[0][1].split()[0].rstrip("+")
    return status, match[0][2]


def prior_accounting(step):
    result = accounting_record(step)
    need(result is not None and result[0] in TERMINAL, "Original Slurm step has not reached a known terminal outcome")
    return result


def wait_for_terminal(step, *, seconds=40, clock=monotonic, wait=sleep):
    deadline = clock() + seconds
    while True:
        result = accounting_record(step)
        if result is not None and result[0] in TERMINAL:
            return result
        remaining = deadline - clock()
        need(remaining > 0, "Original Slurm step did not reach a known terminal outcome within the accounting window")
        wait(min(2, remaining))


def verified_checkpoints(run, participants):
    yield from checkpoints(run, participants)


def finish(run, checkpoint, step, phase):
    need((run / "loss.jsonl").is_file(), "The exact Swift run produced no metric stream")
    updates = read(run / "parameter-update.json")
    need(updates["started_global_step"] < updates["global_step"] and updates["global_step"] == step
         and updates["initial_sha256"] != updates["final_sha256"], "No real adapter parameter update was verified")
    result = {"schema": 1, "step": step, "checkpoint": str(checkpoint),
              "slurm": read(run / "submission.json")["step"], "phase": phase, "parameter_update": updates}
    plan = run / "train-intent.json"
    if plan.is_file() and (initializer := read(plan).get("init_adapter_source")):
        witness = read(run / "adapter-initialization.json")
        need(all(witness.get(k) == v for k, v in initializer.items()) and witness["matched_tensors"] > 0
             and witness["optimizer_initial_entries"] == 0, "Missing original archived initialization evidence")
        result["init_adapter_source"] = initializer
    write_snapshot(run / "train-result.json", result)


def terminal_result(run, total, complete, validation_updates=None):
    stop = run / "stop.json"
    if stop.is_file():
        record = read(stop)
        need(record["reason"] == "dev_loss_plateau", f"Training stopped because of {record['reason']}")
        step = record["global_step"]
        need(step in complete, "The early-stop optimizer and RNG state is missing")
        finish(run, complete[step], step, "dev_loss_stopped")
        return True
    if validation_updates is not None:
        if validation_updates not in complete:
            return False
        witness = read(run / "scheduler-witness.json")
        need(witness["horizon"] == total and witness["validation_updates"] == validation_updates,
             "The qualification checkpoint does not retain its original scheduler horizon")
        finish(run, complete[validation_updates], validation_updates, "qualification_completed")
        return True
    if total in complete:
        finish(run, complete[total], total, "target_completed")
        return True
    return False


def verify_exact_dose(run, updates):
    observed = [json.loads(line) for line in (run / "exposures.jsonl").read_text(encoding="utf-8").splitlines()]
    need(len(observed) == updates and all(
        (item["global_step"], item["actual_samples"], item["cumulative_presentations"]) == (step, 128, step * 128)
        and len(item["ranks"]) == 16 and all(rank["total"] == step * 8 for rank in item["ranks"])
        for step, item in enumerate(observed, 1)), "The original run did not deliver all exact GSM8K batches")


def train(model, run, project, runtime_path, parent, nodes, steps, minutes, port, lr, *,
          initial_checkpoint=None, checkpoint_interval=None, runtime_attestation=None, validation_updates=None):
    need(not set(nodes) & user_held_nodes(REPO), "User/InfiniOps hold intersects the selected nodes")
    runtime, initializer = training_runtime(project, runtime_path, model, verify_weights=True)
    data, data_digest = validate_dataset(model, run, project, len(nodes), steps, runtime)
    if validation_updates is not None:
        need(type(validation_updates) is int and checkpoint_interval is not None
             and 0 < validation_updates <= 5 and validation_updates < checkpoint_interval <= steps
             and initial_checkpoint is None, "Qualification needs a fresh start and an early checkpoint before normal cadence")
    initial_identity = None
    need(initial_checkpoint is None or initializer is None, "Choose either a full restore or an archived adapter initializer")
    if initial_checkpoint is not None:
        initial_checkpoint = initial_checkpoint.resolve(strict=True)
        need(initial_checkpoint.is_relative_to(project.resolve()) and initial_checkpoint.parent.name == "model-output",
             "A resume source must be an existing project model checkpoint")
        probe = dict(verified_checkpoints(initial_checkpoint.parent.parent, len(nodes) * 8))
        matches = [step for step, path in probe.items() if path.resolve() == initial_checkpoint]
        need(len(matches) == 1 and 0 < matches[0] < steps, "Resume checkpoint world and step differ from the planned suffix")
        initial_identity = {"checkpoint": str(initial_checkpoint), "step": matches[0], "members": {
            item.name: file_hash(item) for item in initial_checkpoint.iterdir() if item.is_file()}}
    runtime_digest = file_hash(runtime_path)
    intent = dict(model=model, parent=parent, nodes=nodes, steps=steps, lr=lr, data=data_digest,
                  runtime=runtime_digest, original_launch=file_hash(launch_reference(model)))
    if checkpoint_interval is not None:
        intent["checkpoint_interval"] = checkpoint_interval
    if validation_updates is not None:
        intent["validation_updates"] = validation_updates
    if initial_identity is not None:
        intent["initial_checkpoint"] = initial_identity
    if initializer is not None:
        intent["init_adapter_source"] = initializer
    intent_path = run / "train-intent.json"
    if intent_path.exists():
        need(read(intent_path) == intent, "Use a new run directory for a changed topology, model, data or learning rate")
    else:
        write_snapshot(intent_path, intent)
    previous_attempt = run / "launch-attempt.json"
    complete = dict(verified_checkpoints(run, len(nodes) * 8))
    if previous_attempt.is_file():
        submitted = run / "submission.json"
        need(submitted.is_file() and read(submitted)["attempt"] == read(previous_attempt)["attempt"],
             "A previous attempt has no scheduler receipt; reconcile its exact command before retry")
        status, code = prior_accounting(read(submitted)["step"])
        if status == "COMPLETED" and code == "0:0":
            if "training_continuous_dose" in runtime:
                verify_exact_dose(run, validation_updates or steps)
            if terminal_result(run, steps, complete, validation_updates):
                return
        need("training_continuous_dose" not in runtime, "Reconcile the original continuous-dose attempt before retry")
        need(validation_updates is None, "Reconcile the original qualification rather than restart it")
        need(not (run / "stop.json").is_file(), "A stopped attempt requires its exact outcome to be reviewed")
    if runtime_digest != runtime_attestation:
        validate_runtime_bytes(runtime, project)
    members = set(scheduler("scontrol", "show", "hostnames", _parent_node_list(parent)))
    need(set(nodes) <= members, "Nodes are outside the currently owned parent allocation")
    label = "vlm-" + run.name
    need(not any(f"Name={label}" in row.split() and "State=RUNNING" in row.split()
                 for row in scheduler("scontrol", "show", "step", "-o", parent)), "An exact labeled step is already running")
    if (run / "submission.json").is_file():
        saved = read(run / "submission.json")
        (run / "submission.json").replace(run / ("submission-" + saved["step"] + ".json"))
    resume = complete[max(complete)] if complete else initial_checkpoint
    if "training_continuous_dose" in runtime:
        swift_argv(model, runtime, run, len(nodes), steps, lr, resume, checkpoint_interval, initializer)
    from uuid import uuid4
    attempt = uuid4().hex
    write_snapshot(previous_attempt, {"attempt": attempt, "label": label, "parent": parent})
    write_snapshot(run / "workbench.json", {"schema": 1, "title": MODELS[model][0] + " · 领域 SFT",
        "model": MODELS[model][0], "method": "归档 LoRA 初始化 SFT" if initializer else "公共数据答案/描述 LoRA SFT",
        "target_steps": validation_updates or steps,
        "dataset": {"name": data["source"], "version": data["version"], **data["rows"],
                    "manifest": str(run / "data/data.json"), "sha256": data_digest},
        "metrics": {"path": "loss.jsonl", "format": "jsonl"},
        "script": Path(__file__).resolve().relative_to(project).as_posix(),
        "repo_script": "tools/vlm_long_training/launch.py"})
    invocation = ["srun", f"--jobid={parent}", f"--job-name={label}", f"--nodes={len(nodes)}",
                    f"--ntasks={len(nodes)}", "--ntasks-per-node=1", "--gres=dcu:8",
                    "--mem=224000M", "--exclusive", "--kill-on-bad-exit=1", "--immediate=60", f"--time={minutes}",
                    f"--nodelist={','.join(nodes)}", sys.executable, "-B", str(Path(__file__)), "worker",
                    model, str(run), str(project), str(runtime_path), str(len(nodes)), str(steps), str(port), lr,
                    attempt, str(resume or "")]
    if checkpoint_interval is not None:
        invocation.append(str(checkpoint_interval))
    if validation_updates is not None:
        invocation.append(str(validation_updates))
    subprocess.run(invocation, check=True)
    saved = read(run / "submission.json")
    need(saved["attempt"] == attempt and wait_for_terminal(saved["step"]) == ("COMPLETED", "0:0"),
         "Missing exact scheduler success")
    complete = dict(verified_checkpoints(run, len(nodes) * 8))
    if "training_continuous_dose" in runtime:
        verify_exact_dose(run, validation_updates or steps)
    need(terminal_result(run, steps, complete, validation_updates), "Completed Slurm step misses the target optimizer and RNG state")


def worker(model, run, project, runtime_path, nodes, steps, port, lr, attempt, resume, checkpoint_interval=None,
           validation_updates=None):
    runtime, initializer = training_runtime(project, runtime_path, model, verify_weights=False)
    rank = int(os.environ["SLURM_NODEID"])
    roster = scheduler("scontrol", "show", "hostnames", os.environ["SLURM_STEP_NODELIST"])
    need(len(roster) == nodes and 0 <= rank < nodes, "Slurm task topology differs from planned nodes")
    if rank == 0:
        step = os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"]
        row, = [record for line in scheduler("scontrol", "show", "step", "-o", step)
                if (record := fields(line)).get("StepId") == step]
        write_snapshot(run / "submission.json", {"step": step, "attempt": attempt, "started": row["StartTime"]})
        register_current(project, run.relative_to(project).as_posix())
    cache = run / "cache" / f"node-{rank}"
    for name in ("miopen-db", "miopen-kernels", "xdg", "hf"):
        (cache / name).mkdir(parents=True, exist_ok=True)
    env = {"NNODES": nodes, "NODE_RANK": rank, "NPROC_PER_NODE": 8, "MASTER_ADDR": roster[0], "MASTER_PORT": port,
           "VLM_WORLD_SIZE": nodes * 8, "VLM_TARGET_STEPS": steps,
           "TRAINING_FLOW_DIR": run, "HOME": cache, "HF_HOME": cache / "hf", "XDG_CACHE_HOME": cache / "xdg",
           "MIOPEN_USER_DB_PATH": cache / "miopen-db", "MIOPEN_CUSTOM_CACHE_DIR": cache / "miopen-kernels",
           "HF_HUB_OFFLINE": 1, "TRANSFORMERS_OFFLINE": 1, "PYTHONNOUSERSITE": 1, "OMP_NUM_THREADS": 2,
           "PYTHONPATH": ":".join(runtime["pythonpath"])}
    if initializer and not resume:
        env["VLM_INITIAL_ADAPTER"] = json.dumps(initializer, separators=(",", ":"))
    if validation_updates is not None:
        env["VLM_VALIDATION_UPDATES"] = validation_updates
    cmd = swift_argv(model, runtime, run, nodes, steps, lr, resume, checkpoint_interval, initializer)
    apptainer_options = ["exec", "--rocm", "--no-home"]
    preflight_shell = ""
    if "isolated_training_view" in runtime:
        from isolated_training_mounts import bindings

        needs = [Path(initializer["path"])] if initializer and not resume else []
        if resume and not Path(resume).is_relative_to(run):
            needs.append(Path(resume))
        bind, evaluation = bindings(project, run, runtime, HERE, needs)
        apptainer_options.extend(["--no-mount", "hostfs,cwd,bind-paths"])
        preflight_shell = "test ! -e " + shlex.quote(str(evaluation)) + "; "
    else:
        bind = [f"{project}:{project}:ro", f"{run}:{run}:rw"]
        bind.extend(f"{host}:{guest}:ro" for host, guest in runtime["bind_ro"].items())
    bind.append("/opt/hyhal:/opt/hyhal:ro")
    need(all("," not in value for value in bind), "Unexpected punctuation in bind paths")
    body = "set -e; " + preflight_shell + "source /opt/dtk/env.sh; exec "
    body += shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *cmd])
    apptainer = str(runtime["apptainer"])
    os.execv(apptainer, [apptainer, *apptainer_options, "--bind", ",".join(bind), str(runtime["container"]),
                        "/bin/bash", "-c", body])


def preflight(model, run, project, runtime_path, nodes, steps, lr):
    runtime, initializer = training_runtime(project, runtime_path, model, verify_weights=True)
    data, digest = validate_dataset(model, run, project, nodes, steps, runtime)
    validate_runtime_bytes(runtime, project)
    write_snapshot(run / "preflight.json", {"schema": 1, "data_sha256": digest, "rows": data["rows"],
                   "nodes": nodes, "runtime_sha256": file_hash(runtime_path),
                   "global_batch": nodes * 8 * ACCUMULATION_BY_NODES[nodes],
                   "max_length": runtime.get("training_max_length", int(forward(model)["--max_length"])),
                   "original_launch_sha256": file_hash(launch_reference(model)),
                   "argv": swift_argv(model, runtime, run, nodes, steps, lr, initializer=initializer),
                   "target_ran": False})


def smoke(model, run, project, runtime_path, parent, node, port, lr):
    child = run / "smoke"
    child.mkdir(exist_ok=True)
    data = child / "data"
    if not data.exists():
        data.symlink_to(run / "data", target_is_directory=True)
    need(data.resolve() == (run / "data").resolve(), "Smoke data differs from the pinned training data")
    train(model, child, project, runtime_path, parent, [node], 2, 30, port, lr)


def reload_inventory(run, participants):
    result = read(run / "train-result.json")
    point = result["step"]
    matches = dict(verified_checkpoints(run, participants))
    need(point in matches and str(matches[point]) == result["checkpoint"], "Final checkpoint no longer matches the result")
    path = matches[point]
    members = {file.name: file_hash(file) for file in path.iterdir() if file.is_file()}
    write_snapshot(run / "resume-inventory.json", {"schema": 1, "global_step": point, "files": members,
                   "rng_ranks": participants, "real_resume_executed": False})


def development_metrics(run):
    from math import isfinite

    result = read(run / "train-result.json")
    losses = {}
    with (run / "loss.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if "eval_loss" in row:
                value = row["eval_loss"]
                need(isfinite(value), "Found a nonfinite development loss")
                losses[row["global_step"]] = value
    need(result["step"] in losses, "Final checkpoint has no development loss")
    write_snapshot(run / "development.json", {"schema": 1, "step": result["step"], "eval_loss": losses[result["step"]],
                   "trajectory": losses, "blind_evaluation_executed": False})


def archive(run):
    members = ("train-result.json", "data/data.json", "preflight.json", "smoke/train-result.json", "submission.json",
               "resume-inventory.json", "development.json", "loss.jsonl")
    write_snapshot(run / "record.json", {"schema": 1, "files": {name: file_hash(run / name) for name in members},
                   "formal_platform_or_blind_qualification": False})


def commands(args):
    own = [sys.executable, "-B", str(Path(__file__).resolve())]
    data = [sys.executable, "-B", str(HERE / "prepare.py"), "build", args.model, str(args.run / "data")]
    for name in ("train_source", "dev_source", "train_images", "dev_images", "rights", "asset_root", "archive_manifest"):
        value = getattr(args, name, None)
        if value:
            data.extend(["--" + name.replace("_", "-"), str(value)])
    if getattr(args, "fetch", False):
        data.append("--fetch")
    if prepared_sha := getattr(args, "prepared_data_sha", None):
        data = [*own, "check-data", args.model, str(args.run), str(args.project),
                str(len(args.nodes)), str(args.steps), prepared_sha]
    call = [*own, "train", args.model, str(args.run), str(args.project), str(args.runtime), args.parent,
            ",".join(args.nodes), str(args.steps), str(args.minutes), str(args.port), args.lr]
    fixed = [args.model, str(args.run), str(args.project), str(args.runtime)]
    stages = [
        {"name": "data", "does": "按公开标注及授权清单构建和核对图文 SFT 数据",
         "command": data, "outputs": ["data/train.jsonl", "data/dev.jsonl", "data/media.json", "data/data.json"]},
        {"name": "preflight", "does": "核对共享盘、模型分片和 Swift 命令字节",
         "command": [*own, "preflight", *fixed, str(len(args.nodes)), str(args.steps), args.lr], "outputs": ["preflight.json"]},
        {"name": "smoke", "does": "独立单机八卡实跑两步并检查参数变化和优化器状态",
         "command": [*own, "smoke", *fixed, args.parent, args.nodes[0], str(args.port), args.lr],
         "outputs": ["smoke/train-result.json", "smoke/loss.jsonl"]},
        {"name": "train", "does": "通过 Slurm 运行原生 Swift LoRA，核对独立设备计费与保存状态",
         "command": call, "outputs": ["submission.json", "loss.jsonl", "train-result.json"]},
        {"name": "resume", "does": "新进程检查最终 optimizer/scheduler 与全部 rank RNG 文件，存档可恢复状态清单",
         "command": [*own, "resume-inventory", str(args.run), str(len(args.nodes) * 8)], "outputs": ["resume-inventory.json"]},
        {"name": "evaluate", "does": "从原生 Swift 开发评估提取末步 loss 和轨迹，单列盲测尚缺",
         "command": [*own, "development", str(args.run)], "outputs": ["development.json"]},
        {"name": "record", "does": "独立记录训练、数据、开发评估和检查点清单的 SHA",
         "command": [*own, "record", str(args.run)], "outputs": ["record.json"]},
    ]
    limits = {
        "preflight": "目标计算节点上的真实预处理和设备版本核验在试训收口",
        "resume": "已核对检查点中的状态文件，尚缺新进程恢复后与连续训练的比较",
        "evaluate": "开发集 loss 已接入，仍缺独立盲集上的三臂生成",
        "record": "已归档训练和开发记录，仍缺正式评分及交付验收",
    }
    return {"schema": 1, "stages": [
        {**row, "entry": row["command"][2],
         **({"remaining": limits[row["name"]]} if row["name"] in limits else {})}
        for row in stages
    ]}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "check-data":
        _, model, run, project, nodes, steps, expected = sys.argv[1:]
        _, actual = validate_dataset(model, Path(run), Path(project), int(nodes), int(steps))
        need(actual == expected, "Prepared dataset receipt differs from its frozen SHA-256")
        return
    if len(sys.argv) > 1 and sys.argv[1] in {"worker", "train", "preflight", "smoke"}:
        mode, model, run, project, runtime, *args = sys.argv[1:]
        common = (model, Path(run), Path(project), Path(runtime))
        if mode == "worker":
            nodes, steps, port, lr, attempt, resume, *interval = args
            need(len(interval) <= 2, "Expected checkpoint cadence and optional qualification limit")
            return worker(*common, int(nodes), int(steps), int(port), lr, attempt, resume or None,
                          *(int(value) for value in interval))
        if mode == "preflight":
            nodes, steps, lr = args
            return preflight(*common, int(nodes), int(steps), lr)
        if mode == "smoke":
            parent, node, port, lr = args
            return smoke(*common, parent, node, int(port), lr)
        parent, nodes, steps, minutes, port, lr, *interval = args
        need(len(interval) <= 2, "Expected checkpoint cadence and optional qualification limit")
        save_steps = int(interval[0]) if interval else None
        if save_steps is not None:
            need(0 < save_steps <= int(steps) and int(steps) % save_steps == 0,
                 "Checkpoint interval must divide the planned updates")
        return train(*common, parent, nodes.split(","), int(steps), int(minutes), int(port), lr,
                     checkpoint_interval=save_steps, validation_updates=int(interval[1]) if len(interval) == 2 else None)
    if len(sys.argv) > 1 and sys.argv[1] in {"resume-inventory", "development", "record"}:
        mode, run, *args = sys.argv[1:]
        if mode == "resume-inventory":
            return reload_inventory(Path(run), int(args[0]))
        if mode == "development":
            return development_metrics(Path(run))
        return archive(Path(run))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    for name in ("run", "project", "runtime"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("train-source", "dev-source", "train-images", "dev-images", "rights", "asset-root", "archive-manifest"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--nodes", nargs="+", required=True)
    parser.add_argument("--minutes", type=int, default=720)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--lr", choices=("1e-4", "5e-5", "2.5e-5"), default="1e-4")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--prepared-data-sha", help="SHA-256 of a prepared --run/data/data.json")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    source_args = ("train_source", "dev_source", "train_images", "dev_images", "rights", "asset_root", "archive_manifest")
    if args.prepared_data_sha:
        need(re.fullmatch(r"[0-9a-f]{64}", args.prepared_data_sha)
             and not args.fetch and not any(getattr(args, name) for name in source_args),
             "Use a frozen prepared dataset SHA-256 or builder inputs")
    if args.steps is None:
        args.steps = 25 if len(args.nodes) == 1 else MODELS[args.model][2]
    need(re.fullmatch(r"[0-9]+", args.parent) and len(args.nodes) in ACCUMULATION_BY_NODES
         and len(args.nodes) == len(set(args.nodes)) and all(NODE.fullmatch(n) for n in args.nodes)
         and 1 <= args.minutes <= 1440 and 1024 <= args.port <= 65535 and args.steps > 0,
         "Expected valid Slurm parent/nodes, positive steps and port")
    for name in ("run", "project", "runtime", "train_source", "dev_source", "train_images", "dev_images", "rights",
                 "asset_root", "archive_manifest"):
        if (value := getattr(args, name)) is not None:
            setattr(args, name, value.resolve())
    need(re.fullmatch(r"[A-Za-z0-9-]{1,60}", args.run.name), "Run directory name must be safe as a Slurm label")
    plan = commands(args)
    if not args.execute:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    for key in ("run", "train_source", "dev_source", "train_images", "dev_images", "rights", "asset_root", "archive_manifest"):
        if (value := getattr(args, key)) is not None:
            need(value.is_relative_to(args.project), f"{key} must be under bound shared project")
    need(REPO.is_relative_to(args.project), "Deploy training tools below the shared project")
    import fcntl
    args.run.mkdir(parents=True, exist_ok=True)
    shared(args.run)
    with (args.run / ".flow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepared_data_sha:
            need(file_hash(args.run / "data/data.json") == args.prepared_data_sha,
                 "Prepared dataset receipt differs from its frozen SHA-256")
        return 0 if run_flow(args.run, plan) else 1


if __name__ == "__main__":
    sys.exit(main())
