"""Exercise the original HY-Motion CLIP-only sentence encoder inside a bounded CPU step."""

from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import re
import resource
import sys
import socket
import stat
import time

SOURCE = Path("/input-stage")
MODEL = Path("/input-clip")
OUTCOME = Path("/evidence/CPU-result.json")
UPSTREAM = (
    "hymotion/network/text_encoders/text_encoder.py",
    "hymotion/network/text_encoders/model_constants.py",
    "hymotion/utils/type_converter.py",
)
HIDDEN = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
OFFLINE = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def digest(raw):
    return sha256(raw).hexdigest()


def verified_file(path, pin, hash_content=True):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size != pin["bytes"]:
        raise ValueError("CLIP worker file is missing, aliased or has an unexpected size")
    if hash_content:
        with path.open("rb") as stream:
            raw = stream.read(pin["bytes"] + 1)
        if len(raw) != pin["bytes"] or digest(raw) != pin["SHA256"]:
            raise ValueError("CLIP worker file differs")


def verify_environment(claim, node, job, step, env, affinity, now):
    if (node != claim["node"] or job != claim["parent"] or not step.isdecimal()
            or env.get("SLURM_STEP_GPUS") not in (None, "", "(null)")
            or not 1 <= affinity <= claim["cpu_cores"]
            or not all(env.get(key) == "-1" for key in HIDDEN)
            or not all(env.get(key) == "1" for key in OFFLINE)
            or env.get("USE_HF_MODELS") != "0"
            or env.get("HY_MOTION_CLIP_PATH") != MODEL.as_posix()
            or not 0 < claim["epoch"] <= now < claim["worker_deadline"] <= claim["epoch"] + 360):
        raise ValueError("expected one scoped offline zero-GRES step using the mounted CLIP snapshot")


def encode(claim, torch, model):
    if (model.llm_type is not None or model.llm_text_encoder is not None or model.vtxt_dim != 768
            or model.max_length_sentence_emb != 77 or model._sentence_emb_pooling_mode != "pooler_output"):
        raise ValueError("the original HY-Motion CLIP-only layout differs")
    parameters = list(model.parameters())
    if not parameters or any(p.device.type != "cpu" or p.requires_grad for p in parameters):
        raise ValueError("the CLIP parameters are not frozen CPU weights")
    inputs = claim["inputs"]
    prompts = [row["prompt"] for row in inputs]
    if len(prompts) != 2 or len(set(prompts)) != 2 or [row["split"] for row in inputs] != ["train-candidate", "development"]:
        raise ValueError("expected the two fixed motion prompts and their distinct usages")
    actual = model.encode_sentence_emb(prompts)
    tokenizer = model.sentence_emb_tokenizer
    data = tokenizer(prompts, return_length=False, return_overflowing_tokens=False, truncation=True,
                     return_attention_mask=True, max_length=77, padding=True, return_tensors="pt")
    with torch.no_grad():
        output = model.sentence_emb_text_encoder(input_ids=data["input_ids"], attention_mask=data["attention_mask"])
    if output.pooler_output is None:
        raise ValueError("the official CLIP checkpoint did not expose the actual pooler output")
    reference = output.pooler_output.unsqueeze(1)
    if (tuple(actual.shape) != (2, 1, 768) or actual.device.type != "cpu"
            or not torch.isfinite(actual).all().item() or not torch.equal(reference, actual)
            or torch.equal(actual[0], actual[1])):
        raise ValueError("the original pooled vectors differ from the actual CLIP pooler or lack discrimination")

    rows = []
    for i, row in enumerate(inputs):
        values = actual[i].contiguous()
        length = int(data["attention_mask"][i].sum().item())
        magnitude = float(values.float().norm().item())
        if not 0 < length <= 77 or not 0 < magnitude < 1.0e6:
            raise ValueError("invalid text length or nonzero vector norm")
        rows.append(dict(case=row["case"], split=row["split"], non_padding_tokens=length,
                         vector_SHA256=digest(values.view(torch.uint8).numpy().tobytes()),
                         vector_l2=magnitude))
    return dict(rows=rows, shape=list(actual.shape), dtype=str(actual.dtype), pooler_exact=True,
                output_source="CLIPTextModel.pooler_output", transformers_calls=2)


def main():
    claim = json.loads((SOURCE / "CLAIM.json").read_bytes())
    job, step = (os.environ.get(field, "") for field in ("SLURM_JOB_ID", "SLURM_STEP_ID"))
    node = socket.gethostname().split(".")[0]
    verify_environment(claim, node, job, step, os.environ, len(os.sched_getaffinity(0)), time.time())
    cgroup = Path("/proc/self/cgroup").read_text()
    if not re.search(rf"/job_{job}(?:\.scope)?/step_{step}(?:\.scope)?(?:/|$)", cgroup, re.MULTILINE):
        raise ValueError("actual numbered CPU cgroup is required")
    before = time.monotonic()
    for path in UPSTREAM:
        verified_file(SOURCE / path, claim["upstream_files"][path])
    if {p.name for p in MODEL.iterdir()} != {*claim["asset_files"], "receipt.json", "intent.json"}:
        raise ValueError("installed CLIP asset namespace differs")
    verified_file(MODEL / "receipt.json", claim["asset_receipt"])
    for name, pin in claim["asset_files"].items():
        verified_file(MODEL / name, pin, hash_content=name != "model.safetensors")

    def forbid_network(event, _args):
        if event in {"socket.connect", "socket.getaddrinfo"}:
            raise RuntimeError("network use in offline text validation")
    sys.addaudithook(forbid_network)
    import torch
    import transformers

    if torch.cuda.is_initialized():
        raise ValueError("the CLIP worker must start without a GPU runtime")
    attempts = []

    def forbid_device(*_args, **_kwargs):
        attempts.append(True)
        raise RuntimeError("GPU initialization is outside the original CLIP CPU scope")

    torch.cuda._lazy_init = forbid_device
    torch.set_num_threads(2)
    from hymotion.network.text_encoders import text_encoder as upstream

    if Path(upstream.__file__).resolve() != (SOURCE / UPSTREAM[0]).resolve():
        raise ValueError("unexpected HY-Motion sentence model provider")
    model = upstream.HYTextModel(llm_type=None, sentence_emb_type="clipl", max_length_sentence_emb=77)
    provider = Path(inspect.getfile(type(model.sentence_emb_text_encoder)))
    if digest(provider.read_bytes()) != "46eb6a3523c9e7a188173a7da763c476bd1fa1e3121f8e1ca7b7b9c08655ce2f":
        raise ValueError("unexpected installed CLIPTextModel provider")
    parameters = {"text_model." + name: value
                  for name, value in model.sentence_emb_text_encoder.named_parameters()}
    buffers = {"text_model." + name: value
               for name, value in model.sentence_emb_text_encoder.named_buffers()}
    from safetensors import safe_open

    with safe_open(str(MODEL / "model.safetensors"), framework="pt", device="cpu") as source:
        stored = set(source.keys())
        extra = stored - set(parameters)
        if len(parameters) != 196 or len(stored) != 197 or not set(parameters) <= stored \
                or extra != {"text_model.embeddings.position_ids"}:
            raise ValueError("the installed text graph does not cover all 196 native parameters")
        for name in parameters:
            wanted = source.get_tensor(name)
            actual = parameters[name].detach()
            if actual.dtype != wanted.dtype or actual.shape != wanted.shape or not torch.equal(actual, wanted):
                raise ValueError("native text parameter differs from the published weight")
        positions = "text_model.embeddings.position_ids"
        position_source = source.get_tensor(positions)
        expected = torch.arange(77, dtype=position_source.dtype).unsqueeze(0)
        if not torch.equal(position_source, expected) or (positions in buffers and not torch.equal(buffers[positions], expected)):
            raise ValueError("native position indexes differ from the exact checkpoint")
    evidence = encode(claim, torch, model)
    evidence.update(verified_resident_weight_tensors=len(parameters), verified_position_id_tensor=True)
    if attempts or torch.cuda.is_initialized() or time.time() >= claim["worker_deadline"]:
        raise ValueError("the original offline CPU scope expired or touched GPU")
    result = dict(passed=True, actual_step=job + "." + step, node=node, **evidence,
                  torch_version=torch.__version__, transformers_version=transformers.__version__,
                  wall_seconds=time.monotonic() - before, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  gpu=0, qwen_model_loaded=False, complete_dual_encoder_rows=0,
                  optimizer_updates=0, training_READY=False)
    with OUTCOME.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, sort_keys=True, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
