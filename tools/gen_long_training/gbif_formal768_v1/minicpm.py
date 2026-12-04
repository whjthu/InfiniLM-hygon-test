"""Run real MiniCPM-V 4.6 Swift SFT in an owned Slurm step."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from time import monotonic, sleep

import dataset
from scope import check_config, check_data, read_pinned, triplet_key
from formal_exposures import audit_exposures, TRAIN_SHA

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from cluster_workbench_training import register
from collect_cluster_workbench_slurm import fields, read
from m01_training import _parent_node_list
from training_pipeline_contracts import need_shared_storage
from tuning_queue import user_held_nodes


FIXED = ("--model_type", "minicpmv4_6", "--template", "minicpmv4_6", "--torch_dtype", "bfloat16",
         "--tuner_type", "lora", "--target_modules", "all-linear", "--lora_rank", "16", "--lora_alpha", "32",
         "--lora_dropout", "0.05", "--freeze_vit", "true", "--freeze_aligner", "true", "--freeze_llm", "false",
         "--attn_impl", "sdpa", "--gradient_checkpointing", "false", "--vit_gradient_checkpointing", "false",
         "--max_length", "4096", "--max_pixels", "262144", "--per_device_train_batch_size", "1",
         "--warmup_steps", "5", "--max_grad_norm", "1.0",
         "--lr_scheduler_type", "cosine", "--optim", "adamw_torch", "--adam_beta1", "0.9", "--adam_beta2", "0.95",
         "--adam_epsilon", "1e-08", "--weight_decay", "0.1", "--split_dataset_ratio", "0.0",
         "--dataloader_num_workers", "4", "--packing", "false", "--padding_free", "false",
         "--padding_side", "right", "--seed", "42", "--data_seed", "42", "--save_strategy", "steps",
         "--logging_steps", "1", "--save_only_model", "false", "--report_to", "none", "--add_version", "false")
ASSETS = ("model", "swift", "processor", "vision", "framework", "container", "apptainer")
MODEL_MANIFEST = "code/bw1000/training-minicpm-final-tail-r2/MODEL_FILES.json"
MODEL_MANIFEST_SHA256 = "ddcb8756dc66474f348bd81bb1730874ba78af8b46567e6a99596cedf5594ae6"
ARCHIVE_ROOT = Path("models/domain-model-archive")
FORMAL_USE_SHA = "6de78ffd61192094b5e5b3cacd873bd0d6feef98dc37a07d19754cb50b3b65dc"
QUALIFICATION_SHA = "a456285b437151ab42e96233bff132308a11ca8875d9b05ed8dec9843bf3d00a"
FORMAL_SCOPE = "results/minicpm-gbif-three-image-train-dev-v1/formal-matched768-v1"
FORMAL_FILES = {"scope.py", "minicpm_progress.py", "minicpm_pilot_progress.py",
                "formal_exposures.py", "continuous_sft_batches.py"}


def default_assets(project):
    return {key: (project / member).as_posix() for key, member in {
        "model": "results/training-minicpm-original-model-v1/MiniCPM-V-4.6",
        "swift": "results/training-vlm-swift-offline-runtime-v1",
        "processor": "results/training-minicpm-hygon-processor-r2/cpu/runtime-site",
        "vision": "results/training-qwen-vision014-CPU-v2/vision",
        "framework": "results/training-qwen-a68952c-swift-initial-CPU-v1/framework",
        "container": "containers/dtk26-sandbox-r1"
    }.items()} | {"apptainer": "/public/software/apps/apptainer/1.3.4/bin/apptainer"}


def asset_identity(config, project):
    manifest = dataset.pinned(project, MODEL_MANIFEST, MODEL_MANIFEST_SHA256)
    weights = Path(config["assets"]["model"]).resolve(strict=True)
    members = json.loads(manifest.read_bytes())["files"]
    if len(members) != 10 or "model.safetensors" not in members:
        raise ValueError("Original MiniCPM model member count changed")
    for name, expected in members.items():
        path = dataset.pinned(weights, name, expected["SHA256"])
        if path.stat().st_size != expected["bytes"]:
            raise ValueError("MiniCPM model member size changed")
    return MODEL_MANIFEST_SHA256


def validate(config):
    check_config(config)
    if (any(key in config for key in ("pilot_updates", "pilot_global_batch", "resume_from", "init_adapter", "pilot_train_only"))
            or config["usage"]["sha256"] != FORMAL_USE_SHA or config["qualification"]["sha256"] != QUALIFICATION_SHA
            or set(config.get("sampler", {})) != {"path", "sha256"} or config["minutes"] != 1440
            or set(config["formal_files"]) != FORMAL_FILES):
        raise ValueError("The exact formal three-image recipe starts fresh and requires its independently verified sampler")
    nodes = config["nodes"]
    if (len(nodes) not in {1, 8, 16} or len(set(nodes)) != len(nodes) or
            any(not re.fullmatch(r"[\w-]+", node, re.ASCII) for node in nodes)):
        raise ValueError("Need unique 1, 8 or 16 Slurm nodes")
    if len(nodes) == 1 and config["steps"] != 25 and config.get("data_contract") is None:
        raise ValueError("Specify frozen data coverage for a one-node run beyond the 25-step smoke")
    if not re.fullmatch(r"[0-9]+", config["parent"]):
        raise ValueError("Invalid parent allocation")
    for name, minimum, maximum in (("steps", 25, 100000), ("minutes", 1, 1440),
                                   ("port", 1024, 65535), ("save_steps", 1, 1000)):
        if type(config[name]) is not int or not minimum <= config[name] <= maximum:
            raise ValueError(f"Invalid {name}")
    if config["steps"] % config["save_steps"]:
        raise ValueError("The final step must be a scheduled checkpoint")
    if "pilot_updates" in config or "pilot_global_batch" in config:
        limit, batch = config.get("pilot_updates"), config.get("pilot_global_batch")
        ranks = len(nodes) * 8
        if (type(limit) is not int or not 1 <= limit < config["save_steps"]
                or type(batch) is not int or batch < ranks or batch % ranks
                or config.get("resume_from") or not config.get("data_contract")):
            raise ValueError("Pilot needs a fresh fixed-data start, an early stop and an integral global batch")
    if "pilot_train_only" in config and (config["pilot_train_only"] is not True or "pilot_updates" not in config):
        raise ValueError("Train-only mode is limited to bounded qualification")
    learning_rate = config.get("learning_rate", 0.0001)
    if type(learning_rate) not in (int, float) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite")
    data = config.get("data_contract")
    if data is not None and (
        not isinstance(data, dict) or set(data) != {"receipt_sha256", "minimum_rows", "minimum_training_groups"}
        or not isinstance(data["receipt_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", data["receipt_sha256"])
        or not isinstance(data["minimum_rows"], dict) or set(data["minimum_rows"]) != set(dataset.SPLITS)
        or any(type(count) is not int or count < 0 for count in data["minimum_rows"].values())
        or type(data["minimum_training_groups"]) is not int or data["minimum_training_groups"] <= 0
    ):
        raise ValueError("Expected a frozen dataset receipt and positive coverage for each split")
    if set(config["assets"]) != set(ASSETS):
        raise ValueError("Expected the reviewed runtime paths")
    for path in config["assets"].values():
        if not isinstance(path, str) or not Path(path).is_absolute() or any(c in path for c in ",:\n"):
            raise ValueError("Invalid runtime asset path")
    if "init_adapter" in config:
        source = config["init_adapter"]
        if (config.get("resume_from") or not isinstance(source, dict)
                or set(source) != {"training_step", "model_card_sha256"}
                or not isinstance(source["training_step"], str)
                or not re.fullmatch(r"[0-9]+\.[0-9]+", source["training_step"])
                or not isinstance(source["model_card_sha256"], str)
                or not re.fullmatch(r"[a-f0-9]{64}", source["model_card_sha256"])):
            raise ValueError("An archived adapter initializer requires a numbered step and model card hash, with no resume")
    return config


def adapter_initialization(config, project, *, verify_weights=True):
    source = config.get("init_adapter")
    if source is None:
        return None
    archive = dataset.inside(project, ARCHIVE_ROOT / source["training_step"])
    card_path = dataset.pinned(archive, "model-card.json", source["model_card_sha256"])
    card = json.loads(card_path.read_bytes())
    if card["state"] != "ARCHIVED" or card["slurm_step"] != source["training_step"]:
        raise ValueError("The archived adapter does not match the requested training step")
    original_recipe = json.loads(dataset.pinned(project, card["recipe"], card["recipe_sha256"]).read_bytes())
    if Path(original_recipe["assets"]["model"]).resolve() != Path(config["assets"]["model"]).resolve():
        raise ValueError("The archived adapter targets a different base model")
    expected = card["adapter_files_sha256"]
    if set(expected) != {"adapter_config.json", "adapter_model.safetensors"}:
        raise ValueError("The model card must pin both adapter files")
    adapter_config = json.loads(dataset.pinned(archive, "adapter_config.json", expected["adapter_config.json"]).read_bytes())
    if (adapter_config.get("peft_type") != "LORA" or adapter_config.get("task_type") != "CAUSAL_LM"
            or (adapter_config.get("r"), adapter_config.get("lora_alpha"), adapter_config.get("lora_dropout")) != (16, 32, 0.05)
            or adapter_config.get("bias", "none") != "none" or adapter_config.get("modules_to_save")):
        raise ValueError("The initializer must match the MiniCPM language LoRA recipe")
    if verify_weights:
        dataset.pinned(archive, "adapter_model.safetensors", expected["adapter_model.safetensors"])
    return dict(source, path=str(archive), adapter_files_sha256=expected)


def swift_args(config, train, dev, directory, resume=None, init_adapter=None):
    accumulation = (str(config["pilot_global_batch"] // (8 * len(config["nodes"])))
                    if "pilot_updates" in config else {1: "4", 8: "2", 16: "1"}[len(config["nodes"])])
    args = ["python3", "-B", "-m", "torch.distributed.run", "--nnodes=1", "--nproc-per-node=8",
            "--rdzv-backend=static", "--master-addr=127.0.0.1", f"--master-port={config['port']}",
            "--node-rank=0", "--rdzv-conf=timeout=60", "--max-restarts=0", "/swift-runtime/site/swift/cli/sft.py",
            *FIXED, "--truncation_strategy", "delete", "--strict", "true", "--logging_nan_inf_filter", "false", "--model", config["assets"]["model"],
            "--learning_rate", str(config.get("learning_rate", "0.0001")),
            "--dataset", str(train), "--output_dir", str(directory / "model"),
            "--max_steps", str(config["steps"]), "--gradient_accumulation_steps", accumulation,
            "--save_steps", str(config["save_steps"]), "--eval_steps", str(config["save_steps"]),
            "--save_total_limit", "8", "--remove_unused_columns", "false", "--external_plugins", str(Path(__file__).with_name("minicpm_progress.py")),
            "--callbacks", "minicpm_long_progress"]
    if config.get("pilot_train_only"):
        args.extend(("--eval_strategy", "no"))
    else:
        args.extend(("--val_dataset", str(dev)))
    if "pilot_updates" in config:
        args.extend(("--remove_unused_columns", "false"))
    if resume:
        args.extend(("--resume_from_checkpoint", str(resume)))
    if init_adapter:
        args.extend(("--adapters", init_adapter["path"]))
    return args


def resolve_inputs(run, *, training_only=False):
    ready = json.loads((run / "dataset/receipt.json").read_bytes())
    if ready["model"] != "minicpm" or not min(ready["rows"]["train"], ready["rows"]["dev"]):
        raise ValueError("MiniCPM needs train and development data")
    train = dataset.pinned(run, ready["outputs"]["train"], ready["output_sha256"]["train"])
    dev = None if training_only else dataset.pinned(run, ready["outputs"]["dev"], ready["output_sha256"]["dev"])
    return ready, train, dev


def check_training_data(config, run, ready):
    project = run.parents[1]
    check_data(project, run, config)
    approved = read_pinned(project / config["usage"]["path"], FORMAL_USE_SHA)
    if (approved.get("internal_research_full_dose_authorized") is not True
            or approved.get("dispatch_authorized_by_this_receipt") is not False
            or approved.get("checkpoint_replay_authorized") is not False
            or approved["frozen_training"]["manifest_sha256"] != TRAIN_SHA
            or approved["total_triplet_presentations"] != 24576 or approved["total_image_slots"] != 73728):
        raise ValueError("The signed decision does not authorize exactly this internal 768-step use")
    if ready["output_sha256"]["train"] != TRAIN_SHA:
        raise ValueError("The actual GBIF training manifest differs")
    return formal_sampler(config, project)


def formal_sampler(config, project):
    path = (project / config["sampler"]["path"]).resolve(strict=True)
    if not path.is_relative_to(project / "incoming/minicpm-gbif-formal768-native-sampler-v1"):
        raise ValueError("Expect the original independent CPU sampler output")
    sampler = read_pinned(path, config["sampler"]["sha256"])
    observed = (sampler["device"], sampler["rank_coordinates"], sampler["native_rows"], sampler["global_batch"],
                sampler["updates"], sampler["total_exposures"], sampler["total_image_slots"], sampler["native_tail_excluded"])
    if (observed != ("cpu",8,4808,32,768,24576,73728,0) or len(sampler["rank_order_sha256"]) != 8
            or sampler["epoch_counts_per_rank"] != [601] * 5 + [67]):
        raise ValueError("Native sampler did not prove every full batch and rank")
    return sampler


def training_label(project, directory):
    relative = directory.relative_to(project)
    if not re.fullmatch(r"[a-z0-9-]{1,48}", relative.name):
        raise ValueError("Expected a short lowercase training stage name")
    scope = sha256(relative.as_posix().encode("utf-8")).hexdigest()[:16]
    return f"minicpm-{relative.name[:31]}-{scope}"


def running_step(parent, label, job, step_id):
    if job != parent or not re.fullmatch(r"[0-9]+", step_id):
        raise ValueError("Expected a numbered step in the configured Slurm allocation")
    handle = f"{job}.{step_id}"
    rows = [row for line in read("scontrol", "show", "step", "-o", handle)
            if (row := fields(line)).get("StepId") == handle]
    if len(rows) != 1:
        raise ValueError(f"Expected one exact Slurm record for {handle}, got {len(rows)}")
    record = rows[0]
    if record.get("Name") != label or record.get("State") != "RUNNING" or not record.get("StartTime"):
        raise ValueError(f"Unexpected label, state or start time for Slurm step {handle}")
    return record


def worker(config, run, directory, project):
    nodes = read("scontrol", "show", "hostnames", os.environ["SLURM_STEP_NODELIST"])
    if set(nodes) != set(config["nodes"]) or len(nodes) != len(config["nodes"]):
        raise ValueError("SLURM actual nodes differ from recipe")
    rank = int(os.environ["SLURM_NODEID"])
    if rank == 0:
        label = training_label(project, directory)
        record = running_step(config["parent"], label, os.environ["SLURM_JOB_ID"], os.environ["SLURM_STEP_ID"])
        step, started = record["StepId"], record["StartTime"]
        with (directory / "submission.json").open("x", encoding="utf-8", newline="\n") as marker:
            json.dump({"step": step, "started": started}, marker)
            marker.write("\n")
        register(project, directory.relative_to(project).as_posix(), step, label, started)
    _, train, dev = resolve_inputs(run, training_only=config.get("pilot_train_only", False))
    cache = directory / "runtime-cache" / f"node-{rank}"
    for item in ("miopen-db", "miopen-kernels", "xdg"):
        (cache / item).mkdir(parents=True, exist_ok=True)
    assets = config["assets"]
    env = dict(NNODES=str(len(nodes)), NODE_RANK=str(rank), NPROC_PER_NODE="8",
               MASTER_ADDR="127.0.0.1", MASTER_PORT=str(config["port"]), TRAINING_FLOW_DIR=str(directory),
               HOME=str(cache), HF_HOME=str(cache), MIOPEN_USER_DB_PATH=str(cache / "miopen-db"),
               MIOPEN_CUSTOM_CACHE_DIR=str(cache / "miopen-kernels"), XDG_CACHE_HOME=str(cache / "xdg"),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2", PYTHONNOUSERSITE="1",
               PYTHONPATH=f"/vision:/processor:/swift-runtime/site:{assets['framework']}:{Path(__file__).resolve().parent}")
    data_home = run / "dataset"
    binds = [f"{data_home}:{data_home}:ro", f"{directory}:{directory}:rw", f"{TOOLS}:{TOOLS}:ro", "/opt/hyhal:/opt/hyhal:ro",
             f"{assets['model']}:{assets['model']}:ro", f"{assets['swift']}:/swift-runtime:ro",
             f"{assets['vision']}:/vision:ro", f"{assets['processor']}:/processor:ro",
             f"{assets['framework']}:{assets['framework']}:ro"]
    resume = config.get("resume_from")
    if resume:
        checkpoint = Path(resume).resolve(strict=True)
        if not checkpoint.is_relative_to(run) or checkpoint.is_relative_to(data_home):
            raise ValueError("Resume checkpoint must belong to a prior isolated attempt")
        binds.append(f"{checkpoint}:{checkpoint}:ro")
    init_adapter = adapter_initialization(config, project, verify_weights=False)
    if init_adapter:
        env["TRAINING_INIT_ADAPTER"] = json.dumps(init_adapter, separators=(",", ":"))
    sampler = (project / config["sampler"]["path"]).resolve(strict=True)
    env["MINICPM_FORMAL_GBIF"] = json.dumps(dict(train=str(train), sampler=str(sampler),
                                               sampler_sha256=config["sampler"]["sha256"]))
    binds.append(f"{sampler}:{sampler}:ro")
    command = swift_args(config, train, dev, directory, resume, init_adapter)
    body = "set -e; source /opt/dtk/env.sh; exec " + shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *command])
    os.execv(assets["apptainer"], [assets["apptainer"], "exec", "--rocm", "--no-mount", "home,cwd,hostfs,bind-paths", "--bind", ",".join(binds),
                                   assets["container"], "/bin/bash", "-c", body])


def wait_for_successful_step(step, label=None, timeout=60):
    """Allow accounting to catch up after srun returns, within a single deadline."""
    if not re.fullmatch(r"[0-9]+\.[0-9]+", step):
        raise ValueError("Expected a numbered Slurm step")
    deadline = monotonic() + timeout
    during_accounting = {"PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "RESIZING", "SUSPENDED"}
    while True:
        actual = [row.split("|")[:4] for row in read("sacct", "-nP", "-j", step,
                                                      "-o", "JobIDRaw,State%40,ExitCode,JobName%110")]
        original = [row for row in actual if len(row) == 4 and row[0] == step]
        if original:
            if len(original) != 1 or (label is not None and original[0][3] != label):
                raise ValueError(f"Unexpected Slurm accounting identity for {step}")
            _, state, exit_code, _ = original[0]
            if state == "COMPLETED" and exit_code == "0:0":
                return
            if state not in during_accounting:
                raise ValueError(f"Slurm step {step} ended with {state} {exit_code}")
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Final Slurm accounting is still unavailable for {step}")
        sleep(min(2, remaining))


def finish(config, directory, train=None):
    submission = json.loads((directory / "submission.json").read_bytes())
    step = submission["step"]
    wait_for_successful_step(step)
    end = config.get("pilot_updates", config["steps"])
    checkpoint = directory / "model" / f"checkpoint-{end}"
    required = ("optimizer.pt", "scheduler.pt", "trainer_state.json", "adapter_model.safetensors", "adapter_config.json")
    pins = {name: dataset.file_hash(checkpoint / name) for name in required}
    state = json.loads((checkpoint / "trainer_state.json").read_bytes())
    start = int(Path(config["resume_from"]).name.removeprefix("checkpoint-")) if config.get("resume_from") else 0
    evidence = json.loads((directory / "optimizer-witness.json").read_bytes())
    if (evidence["first_step"] != start or evidence["final_step"] != end
            or evidence["actual_updates"] != list(range(start + 1, end + 1))
            or evidence["initial_adapter_sha256"] == evidence["final_adapter_sha256"]):
        raise ValueError("Optimizer callbacks did not prove actual updates and changed trainable weights")
    if "init_adapter" in config:
        init = evidence.get("init_adapter", {})
        if (any(init.get(k) != value for k, value in config["init_adapter"].items())
                or not init.get("matched_tensors") or init.get("optimizer_initial_entries") != 0):
            raise ValueError("Missing archived adapter and fresh optimizer witness")
    steps = {row["global_step"] for row in dataset.read_manifest(directory / "loss.jsonl")
             if "loss" in row and math.isfinite(row["loss"])}
    if state["global_step"] != end or steps != set(range(start + 1, end + 1)):
        raise ValueError("Durable loss does not cover the actual planned updates")
    ranks = len(config["nodes"]) * 8
    rng = {name: dataset.file_hash(checkpoint / name) for name in (f"rng_state_{index}.pth" for index in range(ranks))}
    result = dict(actual_optimizer_updates=len(evidence["actual_updates"]), ranks=ranks, slurm=step, checkpoint=str(checkpoint),
                optimizer_witness_sha256=dataset.file_hash(directory / "optimizer-witness.json"),
                checkpoint_sha256=pins | rng, observed_utc=datetime.now(timezone.utc).isoformat())
    if "pilot_updates" in config:
        from collections import Counter

        frozen_images = set()
        for row in dataset.read_manifest(train):
            frozen_images.add(triplet_key(row["images"]).hexdigest())
        step_images = [Counter() for _ in range(end)]
        trace_sha256 = {}
        per_rank = config["pilot_global_batch"] // ranks
        for rank in range(ranks):
            trace = directory / f"pilot-inputs-rank{rank}.json"
            data = json.loads(trace.read_bytes())
            if (data["rank"] != rank or len(data["steps"]) != end
                    or any(len(ids) != per_rank or any(i not in frozen_images for i in ids)
                           for ids in data["steps"])):
                raise ValueError("Pilot traces do not cover all real microbatches")
            for counts, ids in zip(step_images, data["steps"]):
                counts.update(ids)
            trace_sha256[trace.name] = dataset.file_hash(trace)
        result["pilot"] = dict(horizon=state["max_steps"], draw_unit="ordered_three_image_row", trace_sha256=trace_sha256,
                               images_per_step=[dict(draws=sum(c.values()), unique_images=len(c),
                                                     maximum_draws_per_image=max(c.values())) for c in step_images])
        if state["max_steps"] != config["steps"]:
            raise ValueError("Pilot changed the scheduler horizon")
    return result


def resume_admission(config, run):
    previous = config.get("resume_from")
    if not previous:
        return None
    checkpoint = Path(previous).resolve(strict=True)
    if not checkpoint.is_relative_to(run) or not re.fullmatch(r"checkpoint-[1-9][0-9]*", checkpoint.name):
        raise ValueError("Resume needs a checkpoint from the same frozen data run")
    start = int(checkpoint.name.split("-")[1])
    original = checkpoint.parent.parent
    intent = json.loads((original / "launch-intent.json").read_bytes())
    observed = json.loads((original / "submission.json").read_bytes())
    if (intent["data_receipt_sha256"] != dataset.file_hash(run / "dataset/receipt.json") or
            intent["steps"] != config["steps"] or intent["save_steps"] != config["save_steps"] or
            len(intent["nodes"]) != len(config["nodes"]) or start >= config["steps"] or start % intent["save_steps"]):
        raise ValueError("Resume data, total schedule or synchronized world size changed")
    handle = observed["step"]
    rows = [row.split("|") for row in read("sacct", "-nP", "-j", handle,
                                          "-o", "JobIDRaw,State%32,ExitCode,Start")]
    terminal = [row for row in rows if len(row) == 4 and row[0] == handle and row[3] == observed["started"]
                and row[1].split()[0].rstrip("+") in {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED"}]
    if len(terminal) != 1:
        raise ValueError("Original exact numbered step is not uniquely terminal")
    required = ["optimizer.pt", "scheduler.pt", "trainer_state.json", "adapter_model.safetensors", "adapter_config.json",
                *(f"rng_state_{index}.pth" for index in range(len(config["nodes"]) * 8))]
    if not all((checkpoint / name).is_file() and (checkpoint / name).stat().st_size > 0 for name in required):
        raise ValueError("Original checkpoint lacks complete optimizer/scheduler/per-rank RNG")
    state = json.loads((checkpoint / "trainer_state.json").read_bytes())
    if state["global_step"] != start:
        raise ValueError("Actual restore step differs")
    return dict(original_step=handle, checkpoint=str(checkpoint), global_step=start,
                members_sha256={name: dataset.file_hash(checkpoint / name) for name in required})


def launch(config, config_path, run, directory, project, output):
    need_shared_storage(run)
    if not run.is_relative_to(project) or not directory.is_relative_to(run) or not output.is_relative_to(directory):
        raise ValueError("Model artifacts must remain in the shared run")
    if not Path(__file__).resolve().is_relative_to(project):
        raise ValueError("Copy the exact adapter and tools into the shared project checkout")
    intent_path = directory / "launch-intent.json"
    if intent_path.exists():
        raise ValueError("This training directory already records a launch; use a new attempt directory")
    if len(set(config["nodes"]) & user_held_nodes(project)):
        raise ValueError("Requested nodes include a user or project hold")
    members = set(read("scontrol", "show", "hostnames", _parent_node_list(config["parent"])))
    if not set(config["nodes"]) <= members:
        raise ValueError("Requested nodes are outside the owned Slurm allocation")
    if not all(Path(loc).exists() for loc in config["assets"].values()):
        raise ValueError("The exact reviewed model or host runtime is not installed")
    ready, train, _ = resolve_inputs(run, training_only=config.get("pilot_train_only", False))
    check_training_data(config, run, ready)
    label = training_label(project, directory)
    if any(fields(line).get("Name") == label for line in read("scontrol", "show", "step", "-o", config["parent"])):
        raise ValueError("A matching numbered step already exists; reconcile it before retry")
    model_manifest = asset_identity(config, project)
    resume_source = resume_admission(config, run)
    init_adapter = adapter_initialization(config, project)
    directory.mkdir(parents=True, exist_ok=True)
    with intent_path.open("x", encoding="utf-8") as marker:
        json.dump(dict(label=label, config_sha256=dataset.file_hash(config_path), nodes=config["nodes"],
                       model_manifest_sha256=model_manifest, steps=config["steps"], save_steps=config["save_steps"],
                       data_receipt_sha256=dataset.file_hash(run / "dataset/receipt.json"),
                       resume_source=resume_source, **({"init_adapter_source": init_adapter} if init_adapter else {}),
                       **({"pilot_updates": config["pilot_updates"]} if "pilot_updates" in config else {})), marker)
    dataset_name = ready.get("dataset_name", "包装净含量")
    dataset.write(directory / "workbench.json", dict(schema=1, title="MiniCPM · " + dataset_name, model="MiniCPM-V-4.6",
                  method="归档 LoRA 初始化 SFT" if init_adapter else "原生语言 LoRA SFT 对照",
                  target_steps=config.get("pilot_updates", config["steps"]),
                  dataset=dict(name=dataset_name, **ready["rows"],
                               sha256=ready.get("manifest_sha256", ready["output_sha256"]["train"]),
                               manifest="dataset/receipt.json"),
                  metrics=dict(path="loss.jsonl", format="jsonl"), script=Path(__file__).resolve().relative_to(project).as_posix(),
                  repo_script="tools/gen_long_training/gbif_formal768_v1/minicpm.py"))
    n = len(config["nodes"])
    subprocess.run(["srun", f"--jobid={config['parent']}", f"--job-name={label}", f"--nodes={n}", f"--ntasks={n}",
                    "--ntasks-per-node=1", "--gres=dcu:8", "--mem=224000M", "--exclusive",
                    "--kill-on-bad-exit=1", "--immediate=60", f"--time={config['minutes']}",
                    "--nodelist=" + ",".join(config["nodes"]), sys.executable, "-B", str(Path(__file__).resolve()),
                    "worker", str(config_path), str(run), str(directory), str(project), str(output),
                    "--config-sha256", dataset.file_hash(config_path)], check=True)
    result = finish(config, directory, train)
    dose = audit_exposures(directory, train, formal_sampler(config, project))
    checkpoints = [directory / "model" / f"checkpoint-{step}" for step in range(96,769,96)]
    for step, cp in zip(range(96,769,96), checkpoints, strict=True):
        trainer_state = json.loads((cp / "trainer_state.json").read_bytes())
        if trainer_state["global_step"] != step or not all((cp / name).is_file() for name in (
                "adapter_config.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt",
                *(f"rng_state_{i}.pth" for i in range(8)))):
            raise ValueError("Scheduled original checkpoint custody is incomplete")
    dataset.write(output, {**result, "formal_dose": dose, "base_model": str(Path(config["assets"]["model"]).resolve(strict=True)),
                          "model_manifest_sha256": model_manifest, "config_sha256": dataset.file_hash(config_path),
                          "data_receipt_sha256": dataset.file_hash(run / "dataset/receipt.json"),
                          "resume_source": resume_source,
                          **({"init_adapter_source": init_adapter} if init_adapter else {})})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("launch", "worker", "render", "preflight"))
    for name in ("config", "run", "directory", "project", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--code-sha256")
    parser.add_argument("--progress-sha256")
    parser.add_argument("--dataset-code-sha256")
    args = parser.parse_args()
    if dataset.file_hash(args.config) != args.config_sha256:
        raise ValueError("MiniCPM config bytes changed")
    pins = ((Path(__file__), args.code_sha256), (Path(__file__).with_name("minicpm_progress.py"), args.progress_sha256),
            (Path(dataset.__file__), args.dataset_code_sha256))
    if any(digest and dataset.file_hash(path) != digest for path, digest in pins):
        raise ValueError("MiniCPM runtime code bytes changed")
    config = validate(json.loads(args.config.read_bytes()))
    for relative, pin in config["formal_files"].items():
        if dataset.file_hash(Path(__file__).resolve().with_name(relative)) != pin:
            raise ValueError("The exact formal sampler, trace or data-contract source changed")
    if args.directory.resolve() != args.project.resolve(strict=True) / FORMAL_SCOPE:
        raise ValueError("Use precisely one scoped formal three-image attempt directory")
    if args.action == "preflight":
        run, project, output = args.run.resolve(strict=True), args.project.resolve(strict=True), args.output.resolve()
        need_shared_storage(run)
        if not output.is_relative_to(run) or not run.is_relative_to(project):
            raise ValueError("Expected a shared project and output")
        ready, train, dev = resolve_inputs(run, training_only=config.get("pilot_train_only", False))
        check_training_data(config, run, ready)
        claimed = set(config["nodes"])
        members = set(read("scontrol", "show", "hostnames", _parent_node_list(config["parent"])))
        missing = [key for key, value in config["assets"].items() if not Path(value).exists()]
        if not claimed <= members or claimed & user_held_nodes(project) or missing:
            raise ValueError("Missing assets or invalid owned Slurm node scope")
        init_adapter = adapter_initialization(config, project)
        dataset.write(output, dict(plan=swift_args(config, train, dev, args.directory, config.get("resume_from"), init_adapter),
                                   nodes=config["nodes"], parent=config["parent"], data_rows=ready["rows"],
                                   data_sha256=dataset.file_hash(run / "dataset/receipt.json"), scope="host preflight",
                                   **({"init_adapter_source": init_adapter} if init_adapter else {})))
    elif args.action == "render":
        _, train, dev = resolve_inputs(args.run, training_only=config.get("pilot_train_only", False))
        init_adapter = adapter_initialization(config, args.project.resolve(strict=True))
        print(json.dumps(swift_args(config, train, dev, args.directory, config.get("resume_from"), init_adapter)))
    elif args.action == "worker":
        worker(config, args.run.resolve(), args.directory.resolve(), args.project.resolve())
    else:
        launch(config, args.config.resolve(), args.run.resolve(), args.directory.resolve(), args.project.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
