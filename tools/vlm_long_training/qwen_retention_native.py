"""Prepare or export bounded teacher records using the actual Qwen Swift SFT template."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path

from qwen_retention_cache import (
    IDENTITY_FIELDS, OCR, VQA, canonical, digest, encode_binding, is_sha,
    load_record, pinned, read_pin, require, semantic_row, sha_bytes, visual_sha,
)


def selection(project, mixture_file, mixture_sha, spec_file, spec_sha, count):
    """Use the exact two original source manifests to tag the first eligible training rows."""
    recipe = json.loads(pinned(project, spec_file, spec_sha).read_bytes())
    mixture_file = pinned(project, mixture_file, mixture_sha)
    mixture = json.loads(mixture_file.read_bytes())
    require(mixture["contract"] == "balanced-two-image-tasks-v1" and mixture["seed"] == recipe["seed"]
            and mixture["source_receipts"] == {x["task"]: x["sha256"] for x in recipe["sources"]}
            and set(mixture["source_receipts"]) == {VQA, OCR}, "Wrong frozen mixture")
    source_keys = {}
    for source in recipe["sources"]:
        original = json.loads(pinned(project, source["receipt"], source["sha256"]).read_bytes())
        manifests = source["manifests"]
        train = pinned(project, manifests["train"], original["jsonl_sha256"]["train"])
        with train.open("rb") as stream:
            for line in stream:
                _, key = semantic_row(line)
                require(source_keys.setdefault(key, source["task"]) == source["task"],
                        "Ambiguous task identity in original training sources")
    mix_train = pinned(project, mixture_file.parent / "train.jsonl", mixture["jsonl_sha256"]["train"])
    chosen, seen = [], set()
    with mix_train.open("rb") as stream:
        for ordinal, line in enumerate(stream):
            photo, key = semantic_row(line)
            tag = source_keys.get(key)
            require(tag in {VQA, OCR}, "Mixed training row is novel")
            if tag == VQA:
                path = pinned(project, photo)
                media_pin = digest(path)
                if media_pin in seen:
                    continue
                seen.add(media_pin)
                chosen.append((dict(ordinal=ordinal, row_sha256=sha_bytes(line), image_sha256=media_pin), line))
                if len(chosen) == count:
                    break
    require(len(chosen) == count, "Not enough distinct TextVQA training photos")
    return chosen, mixture["jsonl_sha256"]["train"]


def provenance(project, path, expected):
    identity = json.loads(pinned(project, path, expected).read_bytes())
    require(set(identity) == IDENTITY_FIELDS, "Incomplete runtime and teacher pins")
    assets = {key: read_pin(project, pin) for key, pin in identity.items()}
    model = assets["base_config"].parent
    require(all(assets[key].parent == model for key in ("base_weight_index", "tokenizer", "tokenizer_config",
                                                       "processor_config")), "Tokenizer or vision assets leave base")
    require(assets["adapter_config"].parent == assets["adapter_weights"].parent, "Archive adapter differs")
    return assets


def template_tool(model, processor):
    from swift.template import get_template

    template = get_template(processor, template_type="qwen3_vl", max_length=4096, max_pixels=262144,
                            padding_side="right", padding_free=False, truncation_strategy="raise")
    template.dummy_model = model
    template.set_mode("train")
    return template


def native_row(template, item, raw, plan_sha, vocab, torch):
    batch = template.data_collator([template.encode(json.loads(raw))])
    ids, labels = batch["input_ids"], batch["labels"]
    pixels = batch["pixel_values"].detach().cpu().contiguous()
    grid = batch["image_grid_thw"].tolist()
    mask = batch.get("attention_mask")
    require(ids.shape == labels.shape and ids.ndim == 2 and ids.shape[0] == 1 and mask is not None
            and mask.shape == ids.shape and bool((mask == 1).all()) and bool(torch.isfinite(pixels).all()),
            "Single unpadded native supervision differs")
    dtype = {torch.float32: "float32-le", torch.bfloat16: "bfloat16-le"}.get(pixels.dtype)
    fingerprint = visual_sha(pixels.view(torch.uint8).numpy().tobytes(), tuple(pixels.shape), dtype, grid)
    binding = encode_binding(plan_sha, item, raw, item["image_sha256"], fingerprint,
                             ids[0].tolist(), labels[0].tolist(), vocab)
    return batch, binding, int(ids.shape[-1])


def sparse_buckets(logits, top_k, torch):
    """Store sorted top token IDs plus the log probability of all remaining IDs."""
    logits = logits.float()
    require(logits.ndim == 2 and 0 < top_k < logits.shape[-1] and bool(torch.isfinite(logits).all()),
            "Teacher returned invalid vocabulary logits")
    # Stable ordering breaks ties by lower token id before serializing in token-ID order.
    ids = logits.argsort(dim=-1, descending=True, stable=True)[:, :top_k].sort(dim=-1).values
    selected = logits.gather(-1, ids)
    tail = logits.scatter(-1, ids, float("-inf")).logsumexp(dim=-1, keepdim=True)
    mass = torch.cat((selected, tail), dim=-1) - logits.logsumexp(dim=-1, keepdim=True)
    return [dict(token_ids=i, log_mass=m) for i, m in zip(ids.tolist(), mass.tolist(), strict=True)]


def verify_teacher(teacher, batch, binding, top_k, torch):
    base = teacher.get_base_model()
    parameters = inspect.signature(base.forward).parameters
    require("logits_to_keep" in parameters, "Native provider has no selective logits API")
    coverage = {"input_ids", "attention_mask", "position_ids", "pixel_values", "image_grid_thw", "mm_token_type_ids"}
    device = torch.device("cuda", 0)
    inputs = {key: value.to(device) for key, value in batch.items() if key in coverage and value is not None}
    require(set(inputs) <= parameters.keys(), "Compiled Qwen provider does not accept native template inputs")
    positions = torch.tensor(binding["positions"], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = teacher(**inputs, logits_to_keep=positions, use_cache=False).logits[0]
        require(list(logits.shape) == [len(binding["positions"]), binding["vocab_size"]],
                "Native selective logits do not match the frozen causal positions")
        return sparse_buckets(logits, top_k, torch)


def run(project, options):
    import torch
    from swift.model import get_model_processor
    from transformers import AutoConfig

    assets = provenance(project, options.identity, options.identity_sha256)
    selected, train_sha = selection(project, options.mixture, options.mixture_sha256, options.spec,
                                    options.spec_sha256, options.rows)
    expected_devices = int(options.mode == "teach")
    parent, step = os.environ.get("SLURM_JOB_ID", ""), os.environ.get("SLURM_STEP_ID", "")
    require(parent.isdecimal() and step.isdecimal() and torch.cuda.device_count() == expected_devices
            and torch.version.hip == "6.3.26113" and version("qwen-vl-utils") == "0.0.14",
            "This exact worker requires a native Slurm step with the registered runtime/device count")
    model_path = str(assets["base_config"].parent)
    cfg = AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    require(cfg.model_type == "qwen3_vl" and not getattr(cfg, "quantization_config", None),
            "Expected the original BF16 Qwen3-VL entry")
    settings = dict(model_type="qwen3_vl", download_model=False, attn_impl="sdpa", torch_dtype=torch.bfloat16)
    teacher = None
    if expected_devices:
        from peft import PeftModel

        model, processor = get_model_processor(model_path, load_model=True, device_map={"": 0}, **settings)
        teacher = PeftModel.from_pretrained(model, str(assets["adapter_config"].parent), is_trainable=False)
        teacher.eval().requires_grad_(False)
    else:
        with torch.device("meta"):
            model, processor = get_model_processor(model_path, return_dummy_model=True, **settings)
        require(model is not None and all(p.is_meta for p in model.parameters()), "Metadata-only model expected")
    template = template_tool(model, processor)
    require(sha_bytes(Path(inspect.getfile(type(template))).read_bytes()) == digest(assets["swift_template"]),
            "Resolved template class file differs from the frozen Swift source")
    plan = dict(schema=1, mode="bounded_train_only", mixture_sha256=options.mixture_sha256,
                train_sha256=train_sha, identity_sha256=options.identity_sha256, spec_sha256=options.spec_sha256,
                selected=[item for item, _ in selected])
    plan_sha = sha_bytes(canonical(plan))
    vocab = cfg.text_config.vocab_size
    records = []
    output = None
    if teacher is not None:
        output = (project / options.output).resolve()
        require(output.parent.is_relative_to(project) and output.parent.is_dir(), "Output must stay on shared storage")
        output.mkdir(mode=0o700, exist_ok=False)
        (output / "plan.json").write_bytes(canonical(plan))
    for item, raw in selected:
        batch, binding, tokens = native_row(template, item, raw, plan_sha, vocab, torch)
        info = dict(ordinal=item["ordinal"], tokens=tokens, supervised_tokens=len(binding["positions"]),
                    binding_sha256=sha_bytes(canonical(binding)))
        if teacher is not None:
            record = dict(schema=1, binding=binding, buckets=verify_teacher(teacher, batch, binding, options.top_k, torch))
            name = f"{item['ordinal']:06d}.json"
            data = canonical(record)
            path = output / name
            with path.open("xb") as stream:
                stream.write(data)
            pin = sha_bytes(data)
            load_record(path, pin, binding, options.top_k)
            info.update(private_file=name, record_sha256=pin)
        records.append(info)
    receipt = dict(plan_sha256=plan_sha, mode=options.mode, step=f"{parent}.{step}", records=records,
                   weights_loaded=teacher is not None, optimizer_updates=0, formal_training_ready=False)
    if teacher is not None:
        with (output / "manifest.json").open("xb") as stream:
            stream.write(canonical(receipt))
    return receipt


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("mode", choices=("encode", "teach"))
    for name in ("mixture", "spec", "identity"):
        p.add_argument(f"--{name}", type=Path, required=True)
        p.add_argument(f"--{name}-sha256", required=True)
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    require(1 <= args.rows <= 16 and 1 <= args.top_k <= 256
            and all(is_sha(getattr(args, f"{k}_sha256")) for k in ("mixture", "spec", "identity"))
            and (args.mode == "teach") == (args.output is not None), "Invalid bounded worker scope")
    print(json.dumps(run(args.project.resolve(strict=True), args), sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
