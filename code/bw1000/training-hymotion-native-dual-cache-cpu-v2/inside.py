"""Create a private 128-frame pilot shard through the original HY-Motion text encoder."""

from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
from unittest.mock import patch


STAGED = Path("/input-stage")
GEOMETRY = Path("/frozen-geometry")
QWEN = Path("/input-qwen")
CLIP = Path("/input-clip")
OUTPUT = Path("/evidence")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read_pinned(path, pin):
    with path.open("rb") as stream:
        data = stream.read(pin["bytes"] + 1)
    need(len(data) == pin["bytes"] and sha256(data).hexdigest() == pin["SHA256"], "frozen input changed: " + path.name)
    return data


def qwen_identity(claim):
    identities = {}
    for name, expected in claim["qwen_shards"].items():
        path = QWEN / name
        entry = path.stat()
        identities[name] = dict(bytes=entry.st_size, inode=entry.st_ino, mtime_ns=entry.st_mtime_ns,
                                ctime_ns=entry.st_ctime_ns)
        need(identities[name] == expected and path.is_file(), "original Qwen shard identity changed")
    return identities


def guard_environment(claim):
    job = os.environ.get("SLURM_JOB_ID", "")
    step = os.environ.get("SLURM_STEP_ID", "")
    node = socket.gethostname().split(".")[0]
    cgroup = Path("/proc/self/cgroup").read_text()
    need(job == claim["parent"] and node == claim["node"] and step.isdecimal()
         and re.search(rf"/job_{job}(?:\.scope)?/step_{step}(?:\.scope)?(?:/|$)", cgroup, re.MULTILINE)
         and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
         and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0", "(null)")
         and len(os.sched_getaffinity(0)) <= claim["cpu_cores"]
         and all(os.environ.get(v) == "-1" for v in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
         and all(os.environ.get(v) == "1" for v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))
         and os.environ.get("HY_MOTION_QWEN_PATH") == str(QWEN)
         and os.environ.get("HY_MOTION_CLIP_PATH") == str(CLIP)
         and claim["epoch"] <= time.time() < claim["worker_deadline"], "exact offline zero-GRES numbered CPU scope required")
    return job + "." + step


def capture_caption_inputs(kwargs, recorded):
    ids = kwargs["input_ids"].detach().cpu()
    mask = kwargs["attention_mask"].detach().cpu()
    need(ids.shape == mask.shape == (1, 229) and ids.ndim == 2, "expected original context padding")
    values = mask[0].tolist()
    used = sum(values)
    need(values == [1] * used + [0] * (229 - used), "expected contiguous right-padded mask")
    recorded.append(dict(
        ids_SHA256=sha256(ids.long().contiguous().numpy().tobytes()).hexdigest(),
        mask_SHA256=sha256(mask.long().contiguous().numpy().tobytes()).hexdigest(),
        visible_input_tokens=used,
    ))


def encode(model, row, torch):
    observed = []
    hook = model.llm_text_encoder.register_forward_pre_hook(
        lambda _module, _args, kwargs: capture_caption_inputs(kwargs, observed), with_kwargs=True)
    try:
        with torch.inference_mode():
            vector, context, length = model.encode([row["prompt"]])
    finally:
        hook.remove()
    need(len(observed) == 1 and model.crop_start == 101 and model.max_length_llm == 229
         and vector.shape == (1, 1, 768) and context.shape == (1, 128, 4096) and length.shape == (1,)
         and int(length[0]) == row["context_length"] == observed[0]["visible_input_tokens"] - 101
         and observed[0]["ids_SHA256"] == row["ids_SHA256"] and observed[0]["mask_SHA256"] == row["mask_SHA256"]
         and all(t.device.type == "cpu" and t.dtype == torch.bfloat16 and bool(torch.isfinite(t).all())
                 for t in (vector, context))
         and bool(vector.abs().max() > 0) and bool(context[:, :int(length[0])].abs().max() > 0),
         "native dual text values or prior physical tokenizer evidence differ")
    return vector.detach().contiguous(), context.detach().contiguous(), int(length[0]), observed[0]


def motion_row(claim, np, torch):
    pins = claim["geometry"]
    geometry = read_pinned(GEOMETRY / "geometry-candidate.private.npz", pins["geometry-candidate.private.npz"])
    mean, std = [np.load(io.BytesIO(read_pinned(GEOMETRY / name, pins[name])), allow_pickle=False).astype(np.float32)
                 for name in ("assets/Mean.npy", "assets/Std.npy")]
    with np.load(io.BytesIO(geometry), allow_pickle=False) as values:
        raw, normalized = values["Female1_raw"], values["Female1_normalized"]
    need(mean.shape == std.shape == (201,) and raw.shape == normalized.shape == (128, 201)
         and raw.dtype == normalized.dtype == np.float32 and np.isfinite(raw).all() and np.isfinite(normalized).all()
         and np.array_equal((raw - mean) / np.where(std < 1e-3, np.float32(1), std), normalized),
         "expected exactly native-qualified Female1 B10 geometry and 128 valid frames")
    return torch.from_numpy(np.ascontiguousarray(normalized))


def publish_cache(claim, row, features, motion, torch):
    import cache_writer

    temporary = OUTPUT / "cache.pending"
    final = OUTPUT / "train-cache"
    temporary.mkdir(mode=0o700)
    (temporary / "shards").mkdir()
    item_id = "accad-female1-b10-128"
    vector, context, length, _ = features
    sample = dict(sample_id=item_id, prompt=row["prompt"], length=128, motion=motion,
                  vtxt_input=vector, ctxt_input=context, ctxt_length=length)
    dataset = temporary / "dataset-manifest.json"
    source = dict(schema_version=1, frames=128, feature_dim=201, attribution=claim["attribution"],
                  source_transform="Subject-specific neutral calibration, retargeting to WoodenMesh, frozen normalization",
                  purpose="internal native one-row training harness", geometry=claim["geometry"],
                  samples=[dict(sample_id=item_id, prompt=row["prompt"], length=128,
                                sources={"geometry": "1103606.5619", "text_binding": "1103606.2760"})])
    cache_writer._write_json(dataset, source)
    digest = cache_writer.sha256_path(dataset)
    part = temporary / "shards/training-cache-00000.pt"
    cache_writer._write_shard(torch, part, 128, [sample], digest)
    loaded = torch.load(part, map_location="cpu", weights_only=True)
    actual, = loaded["samples"]
    need(loaded["frames"] == 128 and loaded["feature_dim"] == 201 and loaded["dataset_manifest_sha256"] == digest
         and set(actual) == set(sample) and all(torch.equal(actual[k], sample[k]) for k in ("motion", "vtxt_input", "ctxt_input"))
         and all(actual[k] == sample[k] for k in ("sample_id", "length", "ctxt_length", "prompt")),
         "frozen native training shard must survive an exact safe readback")
    manifest = temporary / "training-data-manifest.json"
    cache_writer._write_json(manifest, dict(
        schema_version=2, format="hy-motion-training-shards-v1", frames=128, feature_dim=201,
        sample_count=1, sample_ids=[item_id], dataset_manifest=dataset.name, dataset_manifest_sha256=digest,
        shards=[dict(path="shards/" + part.name, sha256=cache_writer.sha256_path(part),
                     sample_count=1, sample_ids=[item_id])]))
    framework = Path("/framework/generation/src")
    loader_file = framework / "genmlu/backends/hy_motion_training.py"
    read_pinned(loader_file, claim["native_consumer"])
    sys.path.insert(0, str(framework))
    from genmlu.backends import hy_motion_training

    need(Path(hy_motion_training.__file__) == loader_file, "unexpected native training cache loader")
    manifest_pin = cache_writer.sha256_path(manifest)
    training, metadata = hy_motion_training._load_hy_motion_training_data(dict(
        training_data_manifest=str(manifest), training_data_manifest_sha256=manifest_pin), torch)
    need(len(training) == 1 and training[0]["length"] == 128 and training[0]["sample_id"] == item_id
         and metadata["frames"] == 128 and metadata["feature_dim"] == 201
         and metadata["training_data_manifest_sha256"] == manifest_pin
         and all(torch.equal(training[0][k], sample[k]) for k in ("motion", "vtxt_input", "ctxt_input")),
         "original training consumer must read the only full-length candidate with exact tensors")
    outcome = dict(dataset_SHA256=digest, shard_SHA256=cache_writer.sha256_path(part),
                   manifest_SHA256=manifest_pin, sample_id=item_id, frames=128, native_training_loader_passed=True,
                   geometry_shape=list(motion.shape), vtxt_shape=list(vector.shape), ctxt_shape=list(context.shape),
                   ctxt_length=length, train_rows=1, private_cache=True)
    need(not final.exists(), "cache was already published")
    temporary.rename(final)
    return outcome


def main():
    claim = json.loads((STAGED / "CLAIM.json").read_bytes())
    step = guard_environment(claim)
    for name, pin in claim["members"].items():
        read_pinned(STAGED / name, pin)
    for name, pin in claim["qwen_members"].items():
        read_pinned(QWEN / name, pin)
    need(not (QWEN / "chat_template.jinja").exists(), "unbound standalone Qwen template")
    before = qwen_identity(claim)
    read_pinned(CLIP / "receipt.json", claim["clip_receipt"])
    clip_model = CLIP / "model.safetensors"
    digest = sha256()
    with clip_model.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    need(clip_model.stat().st_size == claim["clip_model"]["bytes"]
         and digest.hexdigest() == claim["clip_model"]["SHA256"], "frozen CLIP body changed")

    def no_network(event, _args):
        if event in {"socket.connect", "socket.getaddrinfo"}:
            raise RuntimeError("offline encoders cannot access the network")

    sys.addaudithook(no_network)
    import numpy as np
    import torch
    import yaml
    from transformers import AutoModelForCausalLM

    def no_gpu(*_args, **_kwargs):
        raise RuntimeError("GPU initialization in zero-GRES cache producer")

    need(not torch.cuda.is_initialized(), "GPU runtime already initialized")
    torch.cuda._lazy_init = no_gpu
    torch.set_num_threads(claim["cpu_cores"])
    torch.set_num_interop_threads(1)
    import hymotion.network.text_encoders.text_encoder as upstream

    need(Path(upstream.__file__) == STAGED / "hymotion/network/text_encoders/text_encoder.py", "unbound native text provider")
    motion = motion_row(claim, np, torch)
    loading = []
    original = AutoModelForCausalLM.from_pretrained

    def load_checked(*args, **kwargs):
        model, info = original(*args, **kwargs, local_files_only=True, output_loading_info=True)
        need(all(not info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")),
             "Qwen original weight coverage disagrees with native loading")
        loading.append(type(model).__name__)
        return model

    original_config = yaml.safe_load((STAGED / "model-config.yml").read_text(encoding="utf8"))
    configuration = original_config["train_pipeline_args"]["text_encoder_cfg"]
    need(configuration == {"llm_type": "qwen3", "max_length_llm": 128}, "original motion text recipe changed")
    with patch.object(AutoModelForCausalLM, "from_pretrained", staticmethod(load_checked)):
        model = upstream.HYTextModel(**configuration).eval().to(dtype=torch.bfloat16)
    need(loading == ["Qwen3ForCausalLM"] and all(p.device.type == "cpu" and not p.requires_grad for p in model.parameters())
         and model.ctxt_dim == 4096 and model.vtxt_dim == 768, "native frozen dual encoder identity differs")
    rows = claim["inputs"]
    features = [encode(model, row, torch) for row in rows]
    need(before == qwen_identity(claim) and not torch.cuda.is_initialized()
         and not torch.equal(features[0][0], features[1][0]) and not torch.equal(features[0][1], features[1][1])
         and time.time() < claim["worker_deadline"], "target model continuity, text discrimination or budget failed")
    input_summary = [dict(case=row["case"], role=row["role"], context_length=out[2],
                          vtxt_SHA256=sha256(out[0].view(torch.uint8).numpy().tobytes()).hexdigest(),
                          ctxt_SHA256=sha256(out[1].view(torch.uint8).numpy().tobytes()).hexdigest(),
                          **out[3]) for row, out in zip(rows, features)]
    with (OUTPUT / "native-text-evidence.json").open("x", encoding="utf8") as stream:
        json.dump(dict(step=step, native_models=loading+["CLIPTextModel"], inputs=input_summary,
                       native_dual_encoder_rows=2, training_READY=False), stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
    cached = publish_cache(claim, rows[0], features[0], motion, torch)
    readback = dict(step=step, passed=True, native_models=loading + ["CLIPTextModel"], native_dual_encoder_rows=2,
                    cache=cached, inputs=input_summary,
                    development_geometry_written=False, optimizer_updates=0, training_READY=False, gpu_cards=0)
    with (OUTPUT / "CPU-result.json").open("x", encoding="utf8") as stream:
        json.dump(readback, stream, allow_nan=False, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
