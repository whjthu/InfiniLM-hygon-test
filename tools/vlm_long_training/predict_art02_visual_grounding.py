"""Generate comparable ART02 answers from base Qwen and one frozen adapter."""

from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
import json
import os
import re

from art02_visual_grounding import COLORS, SPLITS, digest, output_path, pinned, question, rows, write


def member(root, name):
    resolved = (root / name).resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError("A model or input member escaped its bound shared directory")
    return resolved


def verified_members(root, files):
    if not files:
        raise ValueError("A native evaluation requires an explicit file manifest")
    for name, expected in files.items():
        pinned(member(root, name), expected)


def prompts(path, pin, media, expected, limit=None):
    data = []
    seen = set()
    valid_questions = {question(color) for color in COLORS}
    for row in rows(pinned(path, pin)):
        ident = row["id"]
        image = Path(row["image"])
        if (set(row) != {"id", "image", "sha256", "prompt"} or not re.fullmatch(r"[a-f0-9]{16}", ident)
                or ident in seen or row["prompt"] not in valid_questions or image.name != ident + ".jpg"
                or not image.is_absolute() or image.parent.resolve(strict=True) != media):
            raise ValueError("ART02 prompts contain unexpected fields, question or media")
        seen.add(ident)
        if limit is None or len(data) < limit:
            data.append(row)
    if len(seen) != expected:
        raise ValueError("Prediction input cardinality disagrees with the frozen release")
    return data


def generate(processor, model, row):
    from PIL import Image
    import torch

    with Image.open(pinned(Path(row["image"]), row["sha256"])) as image:
        if image.size != (512, 512) or image.format != "JPEG":
            raise ValueError("Unexpected bound grounding raster")
        rgb = image.convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["prompt"]}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    cpu = processor(text=[text], images=[rgb], return_tensors="pt")
    cpu.pop("token_type_ids", None)
    length = cpu["input_ids"].shape[-1]
    if (not 1 <= length <= 4096 or tuple(cpu["attention_mask"].shape) != (1, length)
            or not bool(cpu["attention_mask"].all()) or cpu.get("pixel_values") is None
            or tuple(cpu["image_grid_thw"].shape) != (1, 3)):
        raise ValueError("The native processor did not produce one complete text-plus-image input")
    args = {k: v.to(device="cuda:0", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
            for k, v in cpu.items()}
    with torch.inference_mode():
        result = model.generate(**args, do_sample=False, max_new_tokens=40)
    answer, = processor.batch_decode(result[:, length:], skip_special_tokens=True)
    return answer


def run_arms(path, cases, model, processor):
    from contextlib import ExitStack
    from contextlib import nullcontext

    path.mkdir(mode=0o700)
    failures = []
    with ExitStack() as stack:
        names = ("base", "adapter")
        streams = {name: stack.enter_context((path / f"{name}.jsonl").open("x", encoding="utf-8", newline="\n"))
                   for name in names}
        for row in cases:
            for name in names:
                try:
                    with model.disable_adapter() if name == "base" else nullcontext():
                        answer = generate(processor, model, row)
                except (OSError, ValueError, RuntimeError) as exc:
                    answer = None
                    failures.append({"id": row["id"], "arm": name, "type": type(exc).__name__})
                streams[name].write(json.dumps({"id": row["id"], "answer": answer}, allow_nan=False) + "\n")
                streams[name].flush()
    write(path / "failures.jsonl", failures)
    return {"cases": len(cases), "failed": len(failures), "sha256": {
        name: digest(path / f"{name}.jsonl") for name in names}}


def execute(project, runtime, output):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if (os.environ.get("SLURM_JOB_ID") != runtime["parent"] or not os.environ.get("SLURM_STEP_ID", "").isdecimal()
            or torch.version.cuda or torch.version.hip != runtime["hip"] or torch.cuda.device_count() != 1):
        raise ValueError("Expected one admitted DCU with the pinned native runtime")
    for package, expected in runtime["packages"].items():
        if version(package) != expected:
            raise ValueError(f"Unexpected native package version: {package}")
    forbidden = set(runtime["forbidden_mounts"])
    if (len(forbidden) < 2
            or "control/multimodal-data-observation/art02-classroom-geometry-original-private-v1" not in forbidden
            or any((project / name).exists() for name in forbidden)):
        raise ValueError("The original ART02 annotations or sealed key must be outside the evaluation container")
    dev_input, blind_input = (member(project, entry["prompts"]) for entry in (runtime["development"], runtime["test"]))
    dev_media, blind_media = (member(project, entry["images"]) for entry in (runtime["development"], runtime["test"]))
    base, adapter = (member(project, runtime[name]["path"]) for name in ("base", "adapter"))
    terminal = json.loads(pinned(member(project, runtime["adapter"]["terminal"]), runtime["adapter"]["terminal_sha256"]).read_bytes())
    trainer = json.loads(pinned(adapter / "trainer_state.json", runtime["adapter"]["files"]["trainer_state.json"]).read_bytes())
    if (terminal["slurm"], terminal["step"], Path(terminal["checkpoint"]).resolve(), trainer["global_step"]) != (
            runtime["adapter"]["slurm"], 640, adapter, 640):
        raise ValueError("An original 640-update checkpoint and terminal record are required")
    for path, name in ((base, "base"), (adapter, "adapter")):
        verified_members(path, runtime[name]["files"])
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(base), local_files_only=True, attn_implementation="sdpa", torch_dtype=torch.bfloat16, device_map={"": 0})
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False).eval().requires_grad_(False)
    processor = AutoProcessor.from_pretrained(str(base), local_files_only=True, max_pixels=262144)
    output.mkdir(mode=0o700)
    dev = prompts(dev_input, runtime["development"]["sha256"], dev_media, SPLITS["dev"][0] * 2, limit=4)
    dev_result = run_arms(output / "development", dev, model, processor)
    write(output / "development-receipt.json", [dev_result])
    if dev_result["failed"]:
        raise RuntimeError("A development forward failed; the blind inputs were not opened")
    test = prompts(blind_input, runtime["test"]["sha256"], blind_media, SPLITS["test"][0] * 2)
    if {row["id"] for row in dev}.intersection(row["id"] for row in test):
        raise ValueError("Development prediction IDs overlap the blind prompts")
    result = run_arms(output / "blind", test, model, processor)
    result.update({"opening_gold": False, "native_step": os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"],
                   "input_manifest_sha256": runtime["test"]["sha256"], "model_loads": 1,
                   "adapter_model_sha256": runtime["adapter"]["files"]["adapter_model.safetensors"]})
    write(output / "prediction-receipt.json", [result])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime-sha", required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    runtime = json.loads(pinned(args.runtime, args.runtime_sha).read_bytes())
    output = output_path(args.output)
    if not output.is_relative_to(project / "results"):
        raise ValueError("Store model predictions under the shared project results")
    execute(project, runtime, output)


if __name__ == "__main__":
    main()
