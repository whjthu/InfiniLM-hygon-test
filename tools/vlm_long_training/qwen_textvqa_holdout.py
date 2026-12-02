"""Evaluate a terminal Qwen adapter on unused public TextVQA image groups."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_m01_textvqa import file_hash
from textvqa_effect import ANNOTATIONS_SHA256, annotations, official_evaluator, score_arm


def emit(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def plan(data, annotation_path, media_zip, output, cap):
    from hashlib import sha256

    receipt = json.loads((data / "data.json").read_bytes())
    inputs = {}
    for split in ("train", "dev"):
        path = data / f"{split}.jsonl"
        inputs[split] = file_hash(path)
        if inputs[split] != receipt["jsonl_sha256"][split]:
            raise ValueError("Training or development manifest changed")
    paths = {Path(img).resolve(strict=True) for split in inputs
             for line in (data / f"{split}.jsonl").read_bytes().splitlines() for img in json.loads(line)["images"]}
    ids = {p.stem for p in paths}
    used = {file_hash(p) for p in paths}
    if file_hash(annotation_path) != ANNOTATIONS_SHA256:
        raise ValueError("Official public validation labels changed")
    rows = json.loads(annotation_path.read_bytes())["data"]
    candidates = [r for r in rows if r["image_id"] not in ids]
    output.mkdir()
    image_dir = output / "media"
    image_dir.mkdir()
    bound = {}
    with ZipFile(media_zip) as archive:
        ids = {r["image_id"] for r in candidates}
        for member in archive.infolist():
            source = Path(member.filename)
            if source.stem not in ids or source.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            if source.stem in bound or not 0 < member.file_size <= 16 << 20:
                raise ValueError("Duplicate or invalid original media entry")
            blob = archive.read(member)
            pin = sha256(blob).hexdigest()
            if pin in used:
                continue
            file = image_dir / source.name
            file.write_bytes(blob)
            bound[source.stem] = {"image": str(file), "image_sha256": pin}
            used.add(pin)
    selected = [{"question_id": r["question_id"], "group": r["image_id"], "question": r["question"],
                 **bound[r["image_id"]]} for r in candidates if r["image_id"] in bound]
    selected.sort(key=lambda r: sha256(f"qwen-7193-public-unused-v1:{r['question_id']}".encode()).hexdigest())
    selected = selected[:cap]
    if len({r["group"] for r in selected}) < 32:
        raise ValueError("Too few independent image groups")
    manifest = output / "prompts.json"
    emit(manifest, {"rows": selected, "excluded_manifest_sha256": inputs})
    return {"prompts_sha256": file_hash(manifest), "rows": len(selected), "image_groups": len({r["group"] for r in selected})}


def evaluate(output, plan_sha, model_path, checkpoint, adapter_sha, annotation_path, framework, parent):
    import torch
    from swift.infer_engine import AdapterRequest, InferRequest, RequestConfig, TransformersEngine
    from swift.model import get_model_processor
    from swift.template import get_template

    prompt_path = output / "prompts.json"
    step = os.environ.get("SLURM_STEP_ID", "")
    if (file_hash(prompt_path) != plan_sha or file_hash(checkpoint / "adapter_model.safetensors") != adapter_sha
            or not step.isdecimal() or os.environ.get("SLURM_JOB_ID") != parent
            or torch.cuda.device_count() != 1 or torch.version.hip is None):
        raise ValueError("Model, holdout or assigned device differs")
    emit(output / "evaluation-step.json", {"step": f"{parent}.{step}", "prompts_sha256": plan_sha})
    prompts = json.loads(prompt_path.read_bytes())["rows"]
    for row in prompts:
        if file_hash(Path(row["image"])) != row["image_sha256"]:
            raise ValueError("Holdout media differs")
    model, processor = get_model_processor(str(model_path), model_type="qwen3_vl", load_model=True,
                                          download_model=False, device_map={"": 0},
                                          torch_dtype=torch.bfloat16, attn_impl="sdpa")
    if model.config.model_type != "qwen3_vl" or getattr(model, "peft_config", {}):
        raise ValueError("Expected the original Qwen3-VL architecture with no attached adapters")
    model.eval().requires_grad_(False)
    template = get_template(processor, template_type="qwen3_vl", max_length=4096, max_pixels=262144,
                            truncation_strategy="raise")
    if template.template_meta.template_type != "qwen3_vl":
        raise ValueError("Resolved Swift template differs from the frozen Qwen3-VL template")
    engine = TransformersEngine(model, template=template, max_batch_size=1)
    config = RequestConfig(max_tokens=128, temperature=0, num_beams=1, n=1, stream=False)
    adapter = AdapterRequest(name="textvqa_960_eval", path=str(checkpoint))
    gold = annotations(annotation_path.read_bytes()) if file_hash(annotation_path) == ANNOTATIONS_SHA256 else None
    if gold is None:
        raise ValueError("Official validation scoring inputs changed")
    scorer = official_evaluator(framework)
    scores = {}
    order = [str(r["question_id"]) for r in prompts]
    for arm, selected in (("base", None), ("adapter", adapter)):
        path = output / f"{arm}.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in prompts:
                record = {"question_id": row["question_id"]}
                try:
                    prompt = row["question"] + "\nReply with only the shortest supported answer. Do not explain."
                    item = InferRequest(messages=[{"role": "user", "content": "<image>\n" + prompt}], images=[row["image"]])
                    response, = engine.infer([item], config, use_tqdm=False, adapter_request=selected)
                    if isinstance(response, BaseException):
                        raise response
                    choice, = response.choices
                    answer = choice.message.content
                    if choice.finish_reason == "length" or not isinstance(answer, str) or not answer.strip():
                        raise ValueError("Empty or capped response")
                    if selected is not None and "textvqa_960_eval" not in getattr(engine.model, "peft_config", {}):
                        raise ValueError("Frozen adapter was not loaded")
                    record.update(status="scored", answer=answer)
                except (OSError, RuntimeError, ValueError, TypeError) as error:
                    record.update(status="failed", reason=type(error).__name__)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
        samples = score_arm(path.read_bytes(), path.name, order, gold, scorer, "raw")
        scores[arm] = {"planned": len(samples), "failed": sum(r["status"] == "failed" for r in samples),
                       "accuracy": sum(r["textvqa_credit_x30"] for r in samples) / (30 * len(samples)),
                       "predictions_sha256": file_hash(path)}
        emit(output / f"{arm}-credits.json", samples)
    emit(output / "result.json", {"slurm": f"{parent}.{step}", "prompts_sha256": plan_sha, "scores": scores,
          "image_groups": len({r["group"] for r in prompts})})


def audit(output, plan_sha):
    prompt_path, result_path = output / "prompts.json", output / "result.json"
    receipt = json.loads((output / "evaluation-step.json").read_bytes())
    result = json.loads(result_path.read_bytes())
    step = receipt["step"]
    if (file_hash(prompt_path) != plan_sha or receipt["prompts_sha256"] != plan_sha
            or result["prompts_sha256"] != plan_sha or result["slurm"] != step):
        raise ValueError("Result and receipt must match the frozen holdout and exact Slurm step")
    rows = subprocess.check_output(["sacct", "-nP", "-j", step, "-o", "JobIDRaw,State,ExitCode,Elapsed"],
                                   text=True, timeout=16).splitlines()
    terminal = [row.split("|") for row in rows if row.startswith(step + "|")]
    if len(terminal) != 1 or terminal[0][1:3] != ["COMPLETED", "0:0"]:
        raise ValueError("The evaluation has no successful terminal accounting")
    prompts = json.loads(prompt_path.read_bytes())["rows"]
    groups = {str(r["question_id"]): r["group"] for r in prompts}
    if len(groups) != len(prompts) or len(set(groups.values())) != result["image_groups"]:
        raise ValueError("Prompt or independent image count changed")
    credits = {}
    for arm in ("base", "adapter"):
        path = output / f"{arm}.jsonl"
        scores = result["scores"][arm]
        if file_hash(path) != scores["predictions_sha256"]:
            raise ValueError("Original predictions changed")
        saved = json.loads((output / f"{arm}-credits.json").read_bytes())
        credits[arm] = {r["sample_id"]: r["textvqa_credit_x30"] for r in saved}
        if (len(saved) != len(groups) or credits[arm].keys() != groups.keys()
                or scores["planned"] != len(groups)
                or scores["failed"] != sum(r["status"] == "failed" for r in saved)
                or scores["accuracy"] != sum(credits[arm].values()) / (30 * len(groups))):
            raise ValueError("Per-question scores and full denominator differ")
    pairs = defaultdict(lambda: [0, 0])
    for question, group in groups.items():
        pair = pairs[group]
        pair[0] += credits["adapter"][question] - credits["base"][question]
        pair[1] += 1
    rng = random.Random(20261203)
    bootstrap = []
    for _ in range(5000):
        picks = rng.choices(list(pairs.values()), k=len(pairs))
        bootstrap.append(sum(total for total, _ in picks) / (30 * sum(count for _, count in picks)))
    bootstrap.sort()
    return dict(result, terminal=terminal[0], result_sha256=file_hash(result_path),
                paired_delta=result["scores"]["adapter"]["accuracy"] - result["scores"]["base"]["accuracy"],
                paired_by_image_bootstrap_95=[bootstrap[125], bootstrap[4874]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    stage = actions.add_parser("plan")
    for k in ("data", "annotation_path", "media_zip", "output"):
        stage.add_argument(k, type=Path)
    stage.add_argument("--cap", type=int, default=128)
    worker = actions.add_parser("evaluate")
    for k in ("output", "plan_sha", "model_path", "checkpoint", "adapter_sha", "annotation_path", "framework", "parent"):
        worker.add_argument(k, type=Path if k in {"output", "model_path", "checkpoint", "annotation_path", "framework"} else str)
    reader = actions.add_parser("audit")
    reader.add_argument("output", type=Path)
    reader.add_argument("plan_sha")
    args = vars(parser.parse_args())
    action = args.pop("action")
    if action == "plan":
        print(json.dumps(plan(**args), allow_nan=False))
    elif action == "audit":
        print(json.dumps(audit(**args), allow_nan=False))
    else:
        evaluate(**args)


if __name__ == "__main__":
    main()
