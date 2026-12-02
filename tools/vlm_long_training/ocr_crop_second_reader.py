"""Run a bounded second-reader OCR check on the frozen visual review set."""

from argparse import ArgumentParser
from collections import Counter
import json
import math
import os
from pathlib import Path
import unicodedata

from qwen_textocr_eval import digest, emit, load_engine, pin, read


QUESTION = ("<image>\nTranscribe the visible printed text in this crop exactly. "
            "Return only the transcription. If the text cannot be read confidently, return [UNCLEAR].")


def load_sample(project, cfg):
    path = pin(project / cfg["sample"], cfg["sample_sha256"])
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if (len(rows) != cfg["rows"] or len({r["id"] for r in rows}) != len(rows)
            or len({r["document_group"] for r in rows}) != len(rows)):
        raise ValueError("Frozen OCR review count or identity differs")
    return rows


def prepare_crops(project, rows, out):
    from PIL import Image

    crops = out / "crops"
    crops.mkdir()
    prompts = []
    for ordinal, row in enumerate(rows, start=1):
        image = Path(row["image"]).resolve(strict=True)
        if not image.is_relative_to(project):
            raise ValueError("Image escapes shared storage")
        pin(image, row["image_sha256"])
        x0, y0, x1, y1 = row["region_xyxy"]
        if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
            raise ValueError("Nonfinite OCR source region")
        with Image.open(image) as im:
            width, height = im.size
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError(f"Source region outside image: {ordinal}")
            pad = max(2, math.floor((y1-y0)*.15))
            roi = (max(0, math.floor(x0)-pad), max(0, math.floor(y0)-pad),
                   min(width, math.ceil(x1)+pad), min(height, math.ceil(y1)+pad))
            path = crops / f"{ordinal:03d}.png"
            crop = im.crop(roi).convert("RGB")
            scale = max(1.0, 32 / min(crop.size))
            if scale > 1:
                crop = crop.resize(tuple(math.ceil(dimension * scale) for dimension in crop.size), Image.Resampling.LANCZOS)
            crop.save(path)
        prompts.append(dict(id=row["id"], image=str(path), image_sha256=digest(path), ordinal=ordinal))
    emit(out / "prompts.json", dict(rows=prompts, instruction=QUESTION))
    return prompts


def canonical(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def compare(answer, chosen, rejected):
    keys = [canonical(value) for value in (answer, chosen, rejected)]
    if not keys[0] or keys[0] == "[unclear]":
        return "unclear"
    if keys[1] == keys[2]:
        return "labels_equivalent"
    if keys[0] == keys[1]:
        return "supports_reference"
    if keys[0] == keys[2]:
        return "supports_candidate_prediction"
    return "different_text"


def worker(project, claim, runtime):
    import torch
    from importlib.metadata import version
    from swift.infer_engine import InferRequest

    c = read(claim)
    rt = read(pin(runtime, c["runtime_sha256"]))
    if (os.environ["SLURM_JOB_ID"] != c["parent"] or not os.environ["SLURM_STEP_ID"].isdecimal()
            or torch.cuda.device_count() != 1 or torch.version.hip != "6.3.26113"
            or version("qwen-vl-utils") != "0.0.14"):
        raise ValueError("Unexpected node or Qwen provider")
    if any(version(name) != wanted for name, wanted in rt["evaluation_package_versions"].items()):
        raise ValueError("Frozen runtime package changed")
    out = project / c["output"]
    data = load_sample(project, c)
    prompts = prepare_crops(project, data, out)
    emit(out / "input-receipt.json", dict(rows=len(prompts), sample_sha256=c["sample_sha256"],
                                         prompts_sha256=digest(out / "prompts.json"), cards=1))
    model = project / c["model"]
    for name, value in c["model_pins"].items():
        pin(model / name, value)
    engine, options = load_engine(model, 0, c["max_new_tokens"])
    notes, outcomes = [], Counter()
    raw = out / "predictions.jsonl"
    with raw.open("x", encoding="utf8", newline="\n") as stream:
        for item, truth in zip(prompts, data, strict=True):
            result = dict(id=item["id"], ordinal=item["ordinal"])
            try:
                request = InferRequest(messages=[dict(role="user", content=QUESTION)], images=[item["image"]])
                with torch.inference_mode():
                    response, = engine.infer([request], options, use_tqdm=False)
                if isinstance(response, BaseException):
                    raise response
                choice, = response.choices
                result.update(answer=choice.message.content, finish_reason=choice.finish_reason)
                status = ("capped" if choice.finish_reason == "length" else
                          compare(choice.message.content, truth["chosen"], truth["rejected"]))
            except (ValueError, RuntimeError, OSError, AttributeError, TypeError) as error:
                result.update(finish_reason="error", error=type(error).__name__)
                status = "failed"
            notes.append(dict(id=item["id"], ordinal=item["ordinal"], assessment=status))
            outcomes[status] += 1
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
    emit(out / "comparisons.json", dict(rows=notes, sample_sha256=c["sample_sha256"]))
    emit(out / "result.json", dict(rows=len(data), outcomes=outcomes, comparisons_sha256=digest(out / "comparisons.json"),
                                  predictions_sha256=digest(raw), sample_sha256=c["sample_sha256"],
                                  slurm=c["parent"] + "." + os.environ["SLURM_STEP_ID"],
                                  model="Qwen3-VL-8B-Instruct bare base", preference_training_authorized=False))


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("project", "claim", "runtime"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    worker(args.project.resolve(strict=True), args.claim, args.runtime)


if __name__ == "__main__":
    main()
