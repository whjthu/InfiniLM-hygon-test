"""Verify archived MiniCPM LoRA weights by generating one development witness per adapter."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

import dataset
import minicpm_eval


def image_prompt(run, role, base):
    ready = json.loads((run / "dataset/receipt.json").read_bytes())
    if ready["rows"]["dev"] <= 0:
        raise ValueError("No development witness")
    source = dataset.pinned(run, ready["outputs"]["dev"], ready["output_sha256"]["dev"])
    with source.open("rb") as stream:
        row = json.loads(next(stream))
    [image] = row["images"]
    prompt = row["messages"][0]
    if (prompt["role"] != role or not prompt["content"].startswith("<image>\n")
            or not Path(image).resolve(strict=True).is_relative_to(base)):
        raise ValueError("Unexpected training development witness")
    return image, prompt, ready


def inputs(project, handles):
    for handle in handles:
        archive = project / "models/domain-model-archive" / handle
        card = json.loads((archive / "model-card.json").read_bytes())
        train = dataset.inside(project, card["training_dir"])
        if card["state"] != "ARCHIVED" or card["slurm_step"] != handle or train.name != "train":
            raise ValueError("Archive identity differs from the completed step")
        if set(card["adapter_files_sha256"]) != {"adapter_config.json", "adapter_model.safetensors"}:
            raise ValueError("Unexpected MiniCPM adapter artifacts")
        for name, expected in card["adapter_files_sha256"].items():
            dataset.pinned(archive, name, expected)
        recipe = dataset.pinned(project, card["recipe"], card["recipe_sha256"])
        runtime = json.loads(recipe.read_bytes())
        image, prompt, ready = image_prompt(train.parent, "user", project)
        if card["dataset_sha256"] != dataset.file_hash(train.parent / "dataset/receipt.json"):
            raise ValueError("Development witness differs from training dataset")
        yield archive, card, runtime, image, prompt, ready["output_sha256"]["dev"]


def verify(project, handles, output):
    from swift.infer_engine import AdapterRequest, InferRequest, RequestConfig, TransformersEngine
    from swift.model import get_model_processor
    from swift.template import get_template
    import torch

    step, parent = os.environ.get("SLURM_STEP_ID", ""), os.environ.get("SLURM_JOB_ID", "")
    if not (step.isdecimal() and parent.isdecimal()) or torch.cuda.device_count() != 1:
        raise ValueError("Reload verification requires an owned live single-GPU Slurm step")
    selected = list(inputs(project, handles))
    assets = selected[0][2]["assets"]
    if any(item[2]["assets"] != assets for item in selected):
        raise ValueError("Archive recipes require different runtime assets")
    loaded, processor = get_model_processor(assets["model"], model_type="minicpmv4_6", load_model=True,
                                             download_model=False, device_map={"": 0}, torch_dtype=torch.bfloat16,
                                             attn_impl="sdpa")
    if loaded is None or hasattr(loaded, "peft_config") or processor.model_meta.template != "minicpmv4_6":
        raise ValueError("Unexpected MiniCPM base or template")
    loaded.eval()
    loaded.requires_grad_(False)
    template = get_template(processor, template_type="minicpmv4_6", max_length=4096, max_pixels=262144,
                            padding_side="right", padding_free=False, truncation_strategy="raise")
    engine = TransformersEngine(loaded, template=template, max_batch_size=1)
    generation = RequestConfig(max_tokens=128, temperature=0, num_beams=1, n=1, stream=False, return_details=True)
    actual = engine._prepare_generation_config(generation)
    if actual.do_sample or actual.num_beams != 1 or actual.max_new_tokens != 128:
        raise ValueError("Unexpected decode settings")
    checks = {}
    for archive, card, _, image, prompt, dev_sha in selected:
        handle = card["slurm_step"]
        name = "archive_" + handle.replace(".", "_")
        with torch.inference_mode():
            response, = engine.infer([InferRequest(messages=[prompt], images=[image])], generation,
                                     use_tqdm=False, adapter_request=AdapterRequest(name=name, path=str(archive)))
        if isinstance(response, BaseException):
            raise response
        choice, = response.choices
        if choice.finish_reason == "length" or name not in getattr(engine.model, "peft_config", {}):
            raise ValueError("Archived adapter did not produce a completed generation")
        answer = minicpm_eval.short_answer(choice.message.content)
        checks[handle] = dict(archive=str(archive), adapter_files=card["adapter_files_sha256"], dev_sha256=dev_sha,
                              answer_chars=len(answer), finish_reason=choice.finish_reason)
    dataset.write(output, dict(schema=1, slurm=parent+"."+step, fixture="one development prompt per adapter",
                              model=assets["model"], checks=checks))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("handles", nargs="+")
    args = parser.parse_args()
    root = args.project.resolve(strict=True)
    output = args.output.resolve()
    if not output.is_relative_to(root) or output.exists() or len(set(args.handles)) != len(args.handles):
        parser.error("Need a fresh output and unique archived handles")
    if not all(len(h.split(".")) == 2 and all(v.isdecimal() for v in h.split(".")) for h in args.handles):
        parser.error("Expected exact numbered Slurm training steps")
    verify(root, args.handles, output)


if __name__ == "__main__":
    main()
