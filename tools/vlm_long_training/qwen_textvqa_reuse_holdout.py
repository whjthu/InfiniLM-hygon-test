"""Compare a Qwen adapter against sealed base and TextVQA checkpoint predictions."""

from argparse import ArgumentParser
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import re

from qwen_textocr_eval import digest, emit, load_engine, pin
from textvqa_effect import ANNOTATIONS_SHA256, annotations, official_evaluator, score_arm


def interval(rows, a, b):
    grouped = defaultdict(lambda: [0, 0])
    for row, left, right in zip(rows, a, b, strict=True):
        score = grouped[row["group"]]
        score[0] += left["textvqa_credit_x30"] - right["textvqa_credit_x30"]
        score[1] += 1
    values = list(grouped.values())
    rng = random.Random(20261203)
    ratios = []
    for _ in range(5000):
        selected = rng.choices(values, k=len(values))
        ratios.append(sum(numerator for numerator, _ in selected) / (30 * sum(count for _, count in selected)))
    ratios.sort()
    return [ratios[125], ratios[4874]]


def run(project, c):
    import torch
    from importlib.metadata import version
    from swift.infer_engine import AdapterRequest, InferRequest

    number = os.environ["SLURM_STEP_ID"]
    if (not number.isdecimal() or os.environ["SLURM_JOB_ID"] != c["parent"]
            or torch.cuda.device_count() != 1 or torch.version.hip != "6.3.26113"
            or version("qwen-vl-utils") != "0.0.14"):
        raise ValueError("Actual Qwen runtime or evaluation allocation differs")
    prompts = json.loads(pin(project / c["prompts"], c["prompts_sha256"]).read_bytes())["rows"]
    if len(prompts) != c["questions"] or len({p["group"] for p in prompts}) != c["image_groups"]:
        raise ValueError("Frozen holdout denominator differs")
    old = project / c["old_output"]
    original = json.loads(pin(old / "result.json", c["old_result_sha256"]).read_bytes())
    if original["slurm"] != c["previous_evaluation"] or original["prompts_sha256"] != c["prompts_sha256"]:
        raise ValueError("Existing scores refer to different prompts or evaluation")
    frozen = {label: pin(old / original_name, c["old_predictions_sha256"][label])
              for label, original_name in (("base", "base.jsonl"), ("cp960", "adapter.jsonl"))}
    for row in prompts:
        media = Path(row["image"]).resolve(strict=True)
        if not media.is_relative_to(project):
            raise ValueError("Holdout image leaves the shared workspace")
        pin(media, row["image_sha256"])
    cp = project / c["checkpoint"]
    candidate = c.get("candidate_label", "cp240")
    if not isinstance(candidate, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", candidate) or candidate in frozen:
        raise ValueError("Invalid candidate label for this holdout")
    for name, value in c["adapter"].items():
        pin(cp / name, value)
    if "training_result_sha256" in c:
        training_result = json.loads(pin(cp.parents[1] / "train-result.json", c["training_result_sha256"]).read_bytes())
        if training_result["slurm"] != c["training_step"] or Path(training_result["checkpoint"]).resolve() != cp.resolve():
            raise ValueError("Candidate checkpoint does not belong to the frozen training attempt")
    engine, options = load_engine(project / c["model"], 0, 128)
    selected = AdapterRequest(name=f"textvqa_{candidate}_eval", path=str(cp))
    output = project / c["output"]
    pred = output / f"{candidate}.jsonl"
    emit(output / "evaluation-step.json", dict(slurm=c["parent"] + "." + number, planned=len(prompts),
                                               prior_evaluation=original["slurm"]))
    with pred.open("x", encoding="utf-8", newline="\n") as stream:
        for row in prompts:
            value = {"question_id": row["question_id"]}
            try:
                prompt = "<image>\n" + row["question"] + "\nReply with only the shortest supported answer. Do not explain."
                item = InferRequest(messages=[{"role": "user", "content": prompt}], images=[row["image"]])
                with torch.inference_mode():
                    result, = engine.infer([item], options, use_tqdm=False, adapter_request=selected)
                if isinstance(result, BaseException):
                    raise result
                choice, = result.choices
                if f"textvqa_{candidate}_eval" not in getattr(engine.model, "peft_config", {}):
                    raise ValueError("The exact candidate adapter did not load")
                if (not isinstance(choice.message.content, str) or not choice.message.content.strip()
                        or choice.finish_reason == "length"):
                    raise ValueError("Empty or capped response")
                value.update(status="scored", answer=choice.message.content)
            except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as err:
                value.update(status="failed", reason=type(err).__name__)
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
    annotation_path = pin(project / c["annotations"], ANNOTATIONS_SHA256)
    gold = annotations(annotation_path.read_bytes())
    framework = project / c["framework"]
    scorer = official_evaluator(framework)
    order = [str(r["question_id"]) for r in prompts]
    credits, scores = {}, {}
    for arm, path in {**frozen, candidate: pred}.items():
        samples = score_arm(path.read_bytes(), path.name, order, gold, scorer, "raw")
        credits[arm] = samples
        scores[arm] = dict(accuracy=sum(r["textvqa_credit_x30"] for r in samples) / (30 * len(samples)),
                           failed=sum(r["status"] != "scored" for r in samples), planned=len(samples),
                           predictions_sha256=digest(path))
    emit(output / "scores-per-question.json", credits)
    result = dict(slurm=c["parent"]+"."+number, training_step=c["training_step"],
                  previous_evaluation=c["previous_evaluation"], prompts_sha256=c["prompts_sha256"],
                  scores=scores, per_question_sha256=digest(output / "scores-per-question.json"))
    result[f"intervals_95_vs_{candidate}"] = {arm: interval(prompts, credits[candidate], credits[arm]) for arm in frozen}
    emit(output / "result.json", result)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("claim", type=Path)
    args = p.parse_args()
    run(args.project.resolve(strict=True), json.loads(args.claim.read_bytes()))


if __name__ == "__main__":
    main()
