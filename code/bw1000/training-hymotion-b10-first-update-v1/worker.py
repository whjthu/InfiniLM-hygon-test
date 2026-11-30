"""Run one native HY Motion Flow Matching update in the dedicated Slurm GPU step."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import socket
import sys
from types import ModuleType

from sealed_pipeline import load_publisher_pipeline


BACKEND = "gencuda/backends/hy_motion_training.py"
BACKEND_SHA = "e23a88e0b78ec16ef76e7c4eb0b254452f0c21a4013f5c5be4cf5dec96e7bb27"
INPUT_MANIFEST_SHA = "bf1e602e709febf7e166f7052170144d7f96f4701dcbf7c76cab5f02f41d51cd"
MODEL_CONFIG_SHA = "ed90095c0d6a8032520ebdd14a2294adb43a19916dd84d4751e36dcecb5c6427"
SAMPLE = "accad-female1-b10-128"
ORIGINAL_CALL = b"        pipeline.load_in_demo(str(checkpoint_path), build_text_encoder=False)"
SEALED_CALL = b"        load_publisher_pipeline(pipeline, checkpoint_path, torch)"


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        value = sha256()
        for raw in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(raw)
    return value.hexdigest()


def seal_backend(raw):
    need(sha256(raw).hexdigest() == BACKEND_SHA and raw.count(ORIGINAL_CALL) == 1,
         "EXACT_QUALIFIED_GENCUDA_BACKEND")
    return raw.replace(ORIGINAL_CALL, SEALED_CALL)


def load_backend(framework, projection):
    path = framework / BACKEND
    code = seal_backend(path.read_bytes())
    with projection.open("xb") as stream:
        stream.write(code)
    sys.path.insert(0, str(framework))
    name = "gencuda.backends._sealed_hy_motion_training"
    module = ModuleType(name)
    module.__file__ = str(projection)
    module.__package__ = "gencuda.backends"
    module.load_publisher_pipeline = load_publisher_pipeline
    sys.modules[name] = module
    exec(compile(code, str(projection), "exec"), vars(module))
    return module, sha256(code).hexdigest()


def assigned_step():
    step = os.environ.get("SLURM_STEP_ID", "")
    parent = os.environ.get("SLURM_JOB_ID")
    need(parent == "1103606" and step.isdecimal() and socket.gethostname().split(".")[0] == "f13r1n14",
         "EXACT_HY_MOTION_NODE_AND_STEP")
    need(any({f"job_{parent}", f"step_{step}"} <= set(row.split(":")[-1].split("/"))
             for row in Path("/proc/self/cgroup").read_text().splitlines()), "EXACT_STEP_CGROUP")
    need(os.environ.get("SLURM_GPUS_ON_NODE") == "1" and os.environ.get("SLURM_STEP_GPUS", "").isdecimal(),
         "EXACT_SINGLE_ASSIGNED_GPU")
    return f"{parent}.{step}"


def recipe(input_manifest, qwen, clip):
    return dict(model="hy-motion-1.0", seed=20260911, variant="HY-Motion-1.0",
                training_data_manifest=str(input_manifest), training_data_manifest_sha256=INPUT_MANIFEST_SHA,
                qwen_path=str(qwen), clip_path=str(clip), lora_target_modules=["qkv", "proj", "fc1", "fc2"],
                lora_rank=4, lora_alpha=8, gradient_checkpointing=True, learning_rate=0.0001, weight_decay=0.01,
                max_grad_norm=1.0, max_steps=1, warmup_steps=0, checkpoint_steps=[1], validate_recovery=False,
                resume_atol=1e-6, cards=[0])


def run(args):
    step = assigned_step()
    need(not os.environ.get("TORCH_FORCE_WEIGHTS_ONLY_LOAD"), "NO_GLOBAL_OVERRIDE_OF_OWNED_CHECKPOINT_REOPEN")
    need(digest(args.weights / "HY-Motion-1.0/config.yml") == MODEL_CONFIG_SHA, "EXACT_PUBLISHER_CONFIG")
    need(digest(args.input_manifest) == INPUT_MANIFEST_SHA, "EXACT_B10_TRAINING_MANIFEST")
    binding = json.loads(args.input_manifest.read_bytes())
    need((binding["frames"], binding["feature_dim"], binding["sample_ids"]) == (128, 201, [SAMPLE]),
         "EXACT_B10_GEOMETRY_AND_ROW")
    for path in (args.source, args.qwen, args.clip):
        need(path.is_dir(), "EXACT_SOURCE_OR_CONDITIONING_PATH_MISSING")
    need(not args.output.exists(), "OWNED_TRAINING_OUTPUT_MUST_BE_NEW")
    import torch
    need(torch.version.hip == "6.3.26113" and torch.cuda.device_count() == 1, "EXACT_TARGET_RUNTIME_AND_DEVICE")
    backend, source_sha = load_backend(args.framework, args.output.parent / "hy_motion_backend_projection.py")
    config = recipe(args.input_manifest, args.qwen, args.clip)
    result = backend.run_hy_motion_training(args.weights, config, args.output, args.source)
    metrics = result["metrics"]
    records = (args.output / "steps.ndjson").read_text(encoding="utf-8").splitlines()
    need(len(records) == metrics["measurement_steps"] == 1, "EXACT_ONE_TRAINING_UPDATE")
    record = json.loads(records[0])
    need(record["global_step"] == 1 and record["sample_id"] == SAMPLE
         and math.isfinite(record["loss"]) and 0 < record["grad_norm"] < math.inf
         and metrics["adapter_sha_before"] != metrics["adapter_sha_after"],
         "EXACT_REAL_FIRST_UPDATE_AND_ADAPTER_CHANGE")
    artifacts = {rel: digest(args.output / rel) for rel in ("checkpoint-1/state.pt", "adapter-final.safetensors")}
    return dict(step=step, sample=SAMPLE, frames=128, dimensions=201,
                case="native_flow_matching_first_update", backend_projection_SHA256=source_sha,
                training_data_manifest_SHA256=INPUT_MANIFEST_SHA, learning_rate=config["learning_rate"],
                completed_optimizer_updates=1, loss=record["loss"], grad_norm=record["grad_norm"],
                adapter_before=metrics["adapter_sha_before"], adapter_after=metrics["adapter_sha_after"],
                peak_GPU_memory=metrics["cuda_memory"], artifact_file_SHA256=artifacts,
                formal_case_qualified=False, domain_effect_qualified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for option in ("framework", "source", "weights", "qwen", "clip", "input-manifest", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    print(json.dumps(run(parser.parse_args()), sort_keys=True, allow_nan=False), flush=True)
