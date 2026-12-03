"""Generate aligned DTD texture predictions from one Qwen3-VL base and optional LoRAs."""

from argparse import ArgumentParser
from contextlib import ExitStack, nullcontext
from importlib.metadata import version
import json
import os
from pathlib import Path

from dtd_texture_contract import COUNTS, PIN, RELEASE, SCHEMA, fingerprint, jsonl, pin, read, unique, vocabulary_prompt, write
from predict_eurosat_closed10_v2 import child, encode, verify_members


def classify_suffix(tokens, eos, cap):
    if not 0 < len(tokens) <= cap:
        raise ValueError("Generated length outside the fixed one-request window")
    first = next((index for index, token in enumerate(tokens) if token in eos), None)
    if first is not None:
        return "ok", tokens[:first]
    return ("cap" if len(tokens) == cap else "failed"), tokens


def input_rows(project, scope, prepared):
    plan = read(pin(prepared / "input-receipt.json", scope["prepared_receipt_sha256"]))
    if (plan["schema"] != SCHEMA or plan["publisher_receipt_sha256"] != PIN
            or plan["rows"] != COUNTS or plan["gold_read"] is not False):
        raise ValueError("Expected the original answer-free DTD preparation receipt")
    split = scope["split"]
    if split not in ("dev", "test"):
        raise ValueError("Prediction is restricted to the frozen development or blind split")
    filename = f"{split}-prompts.jsonl"
    cases = unique(jsonl(pin(prepared / filename, plan["files"][filename])))
    release = Path("datasets/multimodal-releases") / RELEASE
    if len(cases) != COUNTS[split]:
        raise ValueError("Incomplete evaluation denominator")
    if any((project / release / name).exists() for name in ("train.jsonl", "dev.jsonl", "test.jsonl",
            "gold.private.jsonl", "archive-index.private.jsonl")) or (prepared / "train.jsonl").exists() or (prepared / "dev.jsonl").exists():
        raise ValueError("Training and private release records must be absent from the prediction container")
    prompt = vocabulary_prompt(plan["vocabulary"])
    for ident, row in cases.items():
        image = release / "images" / (ident + ".jpg")
        if row["images"] != [str(project / image)] or row["messages"] != [{"role": "user", "content": prompt}]:
            raise ValueError("Prediction prompt or image differs from the frozen answer-free format")
        yield {"id": ident, "image": image.as_posix(), "image_sha256": ident, "prompt": prompt}


def attach_adapters(project, scope, base):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file

    model = base
    for name, arm in scope["adapters"].items():
        if name == "base" or not name.isidentifier():
            raise ValueError("Invalid LoRA arm name")
        checkpoint = child(project, arm["path"])
        pins = arm["members"]
        if set(pins) != {"adapter_config.json", "adapter_model.safetensors", "trainer_state.json"}:
            raise ValueError("An evaluation needs the fixed trained adapter and exact trainer step")
        verify_members(checkpoint, pins)
        if not 0 < arm["updates"] == read(checkpoint / "trainer_state.json")["global_step"]:
            raise ValueError("Unexpected original training checkpoint step")
        if model is base:
            model = PeftModel.from_pretrained(base, str(checkpoint), adapter_name=name, is_trainable=False)
        else:
            model.load_adapter(str(checkpoint), adapter_name=name, is_trainable=False)
        source = load_file(str(checkpoint / "adapter_model.safetensors"), device="cpu")
        actual = get_peft_model_state_dict(model, adapter_name=name, save_embedding_layers=False)
        if set(source) != set(actual) or any(not torch.equal(value.float(), actual[key].detach().cpu().float())
                                            for key, value in source.items()):
            raise ValueError("The actual runtime adapter differs from its original bytes")
    return model.eval().requires_grad_(False)


def generation(model, data, processor, arm, tuned, cap):
    import torch

    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    if not eos or None in eos:
        raise ValueError("Expected the original Qwen end token identity")
    if arm != "base":
        model.set_adapter(arm)
        model.requires_grad_(False)
    context = model.disable_adapter() if arm == "base" and tuned else nullcontext()
    with context, torch.inference_mode():
        result = model.generate(**data, max_new_tokens=cap, do_sample=False, num_beams=1, use_cache=True)
    depth = data["input_ids"].size(-1)
    if tuple(result.shape[:1]) != (1,) or not torch.equal(result[0, :depth], data["input_ids"][0]):
        raise ValueError("The native output does not bind to the original processor tensor")
    status, tokens = classify_suffix(result[0, depth:].tolist(), eos, cap)
    text = processor.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return {"status": status, "prediction": text, "new_token_count": result.size(-1) - depth}


def run(project, prepared, scope, output):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if (scope["generation_cap"] != 128 or torch.cuda.device_count() != 1 or torch.version.cuda
            or os.environ.get("SLURM_JOB_ID") != scope["parent"] or not os.environ.get("SLURM_STEP_ID", "").isdecimal()):
        raise ValueError("Native inference requires its exact one-DCU scope and fixed 128-token ceiling")
    rows = list(input_rows(project, scope, prepared))
    ref = scope["runtime"]
    runtime = read(pin(child(project, ref["path"]), ref["sha256"]))
    if (torch.version.hip != runtime["hip"]
            or any(version(name) != expected for name, expected in runtime["packages"].items())):
        raise ValueError("The actual HIP runtime differs from the frozen run")
    basepath = child(project, runtime["model"])
    verify_members(basepath, runtime["model_files"])
    processor = AutoProcessor.from_pretrained(str(basepath), local_files_only=True, max_pixels=262144)
    base = Qwen3VLForConditionalGeneration.from_pretrained(str(basepath), local_files_only=True,
        attn_implementation="sdpa", dtype=torch.bfloat16, device_map={"": 0})
    if base.config._attn_implementation != "sdpa":
        raise ValueError("The original Qwen runtime did not resolve SDPA")
    model = attach_adapters(project, scope, base)
    output.mkdir(mode=0o700)
    arms = ("base", *scope["adapters"])
    with ExitStack() as stack:
        writers = {arm: stack.enter_context((output / f"{arm}.jsonl").open("x", encoding="utf8")) for arm in arms}
        for row in rows:
            try:
                inputs, identity = encode(project, processor, row)
                data = {key: value.to(device="cuda:0", dtype=torch.bfloat16 if value.is_floating_point() else value.dtype)
                        for key, value in inputs.items()}
            except (OSError, ValueError, RuntimeError) as error:
                for writer in writers.values():
                    writer.write(json.dumps({"id": row["id"], "status": "failed", "error_type": type(error).__name__}) + "\n")
                    writer.flush()
                continue
            for arm, writer in writers.items():
                record = {"id": row["id"], "input_sha256": identity}
                try:
                    record.update(generation(model, data, processor, arm, bool(scope["adapters"]), scope["generation_cap"]))
                except (ValueError, RuntimeError) as error:
                    record.update(status="failed", error_type=type(error).__name__)
                writer.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                writer.flush()
    result = {"step": scope["parent"] + "." + os.environ["SLURM_STEP_ID"],
              "split": scope["split"], "rows": len(rows), "model_loads": 1,
              "prediction_files": {arm: fingerprint(output / f"{arm}.jsonl") for arm in arms},
              "gold_read": False, "private_index_read": False, "generation_cap": scope["generation_cap"]}
    write(output / "native-receipt.json", [result])
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "prepared", "scope", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--scope-sha", required=True)
    args = parser.parse_args()
    scope = read(pin(args.scope, args.scope_sha))
    print(json.dumps(run(args.project.resolve(strict=True), args.prepared, scope, args.output)))


if __name__ == "__main__":
    main()
