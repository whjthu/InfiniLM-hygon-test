"""Run and score a matched two-image Qwen crop evaluation."""

from argparse import ArgumentParser
from collections import Counter
from importlib import import_module
import json
import os
from pathlib import Path
from random import Random
import socket
import subprocess
import unicodedata

from qwen_textocr_eval import digest, emit, load_engine, pin, read, worker_device
from textocr_score import read_index


ARMS = ("center", "human_region")


def read_pairs(project, spec):
    root = (project / spec["release"]).resolve(strict=True)
    receipt = read(pin(root / "receipt.json", spec["receipt_sha256"]))
    if receipt["evaluation_only"] is not True or receipt["counts"]["test"]["rows"] != spec["pairs"]:
        raise ValueError("Expected the exact evaluation-only cohort")
    inputs = {arm: read_index(pin(root / f"{arm}.jsonl", spec["input_sha256"][arm])) for arm in ARMS}
    evidence = read_index(pin(root / "media-evidence.private.jsonl", spec["media_evidence_sha256"]))
    a, b = (inputs[arm] for arm in ARMS)
    if a.keys() != b.keys() or a.keys() != evidence.keys() or len(a) != spec["pairs"]:
        raise ValueError("Matched prompt and media IDs differ")
    originals = set()
    for key, left in a.items():
        right = b[key]
        info = evidence[key]
        if (len(left["images"]) != 2 or len(right["images"]) != 2 or left["images"][0] != right["images"][0]
                or left["images"][1] == right["images"][1] or left["messages"] != right["messages"]
                or [m["role"] for m in left["messages"]] != ["user"]
                or left["messages"][0]["content"].count("<image>") != 2):
            raise ValueError("A pair changed more than the crop")
        for value in (*left["images"], right["images"][1]):
            if not Path(value).resolve(strict=True).is_relative_to(root / "media"):
                raise ValueError("Media escaped the sealed release directory")
        image_sha = info["source_image_sha256"]
        pin(Path(left["images"][0]), image_sha)
        sizes = []
        for arm in ARMS:
            crop = info["crop_evidence"][arm]
            pin(Path(inputs[arm][key]["images"][1]), crop["sha256"])
            x1, y1, x2, y2 = crop["crop_xyxy"]
            sizes.append((x2 - x1, y2 - y1))
        if sizes[0] != sizes[1] or min(sizes[0]) <= 0 or image_sha in originals:
            raise ValueError("Crop size mismatch or repeated independent photograph")
        originals.add(image_sha)
    return root, inputs


def generate(engine, config, row):
    import torch
    from swift.infer_engine import InferRequest

    record = {"id": row["id"]}
    try:
        request = InferRequest(messages=row["messages"], images=row["images"])
        with torch.inference_mode():
            response, = engine.infer([request], config, use_tqdm=False)
        if isinstance(response, BaseException):
            raise response
        choice, = response.choices
        if not isinstance(choice.message.content, str) or choice.finish_reason not in ("stop", "length"):
            raise ValueError("Unexpected response type or finish metadata")
        record.update(text=choice.message.content, finish_reason=choice.finish_reason)
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as error:
        record.update(finish_reason="error", error=type(error).__name__)
    return record


def predict(project, spec, inputs, output):
    runtime = read(pin(project / spec["runtime"], spec["runtime_sha256"]))
    native = import_module("qwen_textocr_eval")
    pin(Path(native.__file__), spec["runtime_source_sha256"])
    job = os.environ["SLURM_JOB_ID"]
    step = f'{job}.{os.environ["SLURM_STEP_ID"]}'
    if job != spec["parent"] or socket.gethostname().split(".")[0] != spec["node"]:
        raise ValueError("Unexpected device placement")
    device, pci = worker_device(0, runtime)
    model = project / spec["model"]
    previous = read(pin(project / spec["prior_claim"], spec["prior_claim_sha256"]))
    if previous["model"] != spec["model"] or not previous["model_pins"]:
        raise ValueError("Cannot bind the previously used frozen base model")
    for name, checksum in previous["model_pins"].items():
        pin(model / name, checksum)
    engine, config = load_engine(model, device, spec["max_new_tokens"])
    files = {}
    from contextlib import ExitStack

    with ExitStack() as stack:
        streams = {arm: stack.enter_context((output / f"{arm}.jsonl").open("x", encoding="utf-8"))
                   for arm in ARMS}
        for i, key in enumerate(sorted(inputs[ARMS[0]])):
            for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
                result = generate(engine, config, inputs[arm][key])
                streams[arm].write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                streams[arm].flush()
    for arm in ARMS:
        files[arm] = digest(output / f"{arm}.jsonl")
    emit(output / "prediction-receipt.json",
         {"step": step, "rows_per_arm": spec["pairs"], "gold_read": False, "pci": pci,
          "model_pins": previous["model_pins"], "input_sha256": spec["input_sha256"], "predictions_sha256": files})


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def score_report(gold, predicted):
    keys = sorted(gold)
    states, observations = {}, {}
    for arm in ARMS:
        if set(predicted[arm]) - gold.keys():
            raise ValueError("Prediction row outside the frozen cohort")
        counts = Counter()
        matches = []
        for key in keys:
            row = predicted[arm].get(key, {})
            finish = row.get("finish_reason", "missing")
            text = row.get("text")
            if finish == "stop" and isinstance(text, str) and normalized(text):
                hit = normalized(text) == normalized(gold[key]["reference"])
                counts["correct" if hit else "incorrect"] += 1
            else:
                hit = False
                counts[finish if finish in ("length", "error", "missing") else "invalid"] += 1
            matches.append(int(hit))
        observations[arm] = matches
        states[arm] = {"correct": sum(matches), "denominator": len(keys), "exact_match": sum(matches) / len(keys),
                       "outcomes": dict(counts)}
    differences = [b - a for a, b in zip(*(observations[arm] for arm in ARMS), strict=True)]
    rng = Random(20261203)
    draws = sorted(sum(rng.choices(differences, k=len(keys))) / len(keys) for _ in range(10000))
    delta = sum(differences) / len(keys)
    return {"scores": states, "paired_photos": len(keys), "human_only_correct": differences.count(1),
            "center_only_correct": differences.count(-1), "absolute_gain": delta,
            "paired_bootstrap_95": [draws[250], draws[9749]],
            "warrants_deployed_localizer_trial": len(keys) >= 24 and delta >= 0.05 and draws[250] > 0}


def score(spec, root, inputs, output):
    receipt = read(output / "prediction-receipt.json")
    step = receipt["step"]
    raw = subprocess.check_output(["sacct", "-nP", "-j", step, "-o", "JobIDRaw,State,ExitCode"],
                                  text=True, timeout=12)
    if (f"{step}|COMPLETED|0:0" not in raw.splitlines() or receipt["gold_read"] is not False
            or receipt["input_sha256"] != spec["input_sha256"] or receipt["rows_per_arm"] != spec["pairs"]):
        raise ValueError("Prediction evidence is not terminal or does not bind the paired inputs")
    gold = read_index(pin(root / "gold.private.jsonl", spec["gold_sha256"]))
    if gold.keys() != inputs[ARMS[0]].keys():
        raise ValueError("Locked gold does not cover the original planned denominator")
    predictions = {arm: read_index(pin(output / f"{arm}.jsonl", receipt["predictions_sha256"][arm])) for arm in ARMS}
    report = score_report(gold, predictions)
    report.update(step=step, gold_sha256=spec["gold_sha256"])
    emit(output / "score.json", report)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("verify-inputs", "predict", "score"))
    for name in ("project", "plan", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--plan-sha256", required=True)
    args = p.parse_args()
    project = args.project.resolve(strict=True)
    spec = read(pin(args.plan, args.plan_sha256))
    root, inputs = read_pairs(project, spec)
    if args.action == "predict":
        predict(project, spec, inputs, args.output)
    elif args.action == "score":
        score(spec, root, inputs, args.output)
    else:
        print(json.dumps({"matched_photos": len(inputs[ARMS[0]]), "arms": ARMS, "gold_read": False}))


if __name__ == "__main__":
    main()
