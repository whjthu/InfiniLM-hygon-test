"""Collect MiniCPM OCR prediction candidates from pinned training rows."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import re
import unicodedata

import dataset
from minicpm_eval import inference_engine, short_answer
from training_pipeline_contracts import need_shared_storage


POLICY = "minicpm-ocr-short-answer-128-v1"


def normalized(value):
    return unicodedata.normalize("NFC", value).strip()


def prepare(project, source, out, receipt_sha, input_sha, shards):
    if not 1 <= shards <= 32 or not all(p.is_relative_to(project) for p in (source, out)):
        raise ValueError("Preparation requires a shared project scope and a bounded shard count")
    receipt = json.loads(dataset.pinned(source, "receipt.json", receipt_sha).read_bytes())
    if "train.jsonl" not in receipt["outputs"] or any(
            name.startswith(("test", "dev", "gold", "blind")) for name in receipt["outputs"]):
        raise ValueError("Expected a training-only OCR release")
    manifest = dataset.pinned(source, "train.jsonl", input_sha)
    prompts, truth, ids, groups = [], [], set(), set()
    for row in dataset.read_manifest(manifest):
        key, group = row["id"], row["document_group"]
        [image] = row["images"]
        user, expected = row["messages"]
        path = Path(image).resolve(strict=True)
        aliases = sorted({normalized(v) for v in row["answer_aliases"]})
        answer = normalized(expected["content"])
        if (not key or key in ids or not group or group in groups
                or user["role"] != "user" or expected["role"] != "assistant"
                or not user["content"].startswith("<image>") or not answer or answer not in aliases
                or not path.is_relative_to(project) or not re.fullmatch("[a-f0-9]{64}", row["image_sha256"])):
            raise ValueError("OCR training input, documented truth or group identity is invalid")
        ids.add(key)
        groups.add(group)
        prompts.append(dict(id=key, document_group=group, image=str(path), image_sha256=row["image_sha256"],
                            prompt=user["content"]))
        truth.append(dict(id=key, aliases=aliases, chosen=expected["content"]))
    if len(prompts) < shards:
        raise ValueError("Every shard must contain real source rows")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    dataset.write_rows(out / "prompts.jsonl", prompts)
    dataset.write_rows(out / "truth.private.jsonl", truth)
    dataset.write(out / "plan.json", dict(schema=1, planned=len(prompts), shards=shards, policy=POLICY,
                  source_train_sha256=input_sha, source_receipt_sha256=receipt_sha,
                  prompts_sha256=dataset.file_hash(out / "prompts.jsonl"),
                  truth_sha256=dataset.file_hash(out / "truth.private.jsonl"), formal_training_authorized=False))


def read_plan(scope, expected):
    plan = json.loads(dataset.pinned(scope, "plan.json", expected).read_bytes())
    path = dataset.pinned(scope, "prompts.jsonl", plan["prompts_sha256"])
    rows = dataset.read_manifest(path)
    if plan["schema"] != 1 or plan["policy"] != POLICY or len(rows) != plan["planned"] or plan["shards"] > len(rows):
        raise ValueError("Prediction plan does not match prompts")
    return plan, rows


def predict(scope, plan_sha, model, shard, out):
    import torch
    from swift.infer_engine import InferRequest

    parent, step = (os.environ.get(name, "") for name in ("SLURM_JOB_ID", "SLURM_STEP_ID"))
    if not (parent.isdecimal() and step.isdecimal()) or torch.cuda.device_count() != 1:
        raise ValueError("Use one explicitly assigned device in a numbered Slurm step")
    plan, rows = read_plan(scope, plan_sha)
    if not 0 <= shard < plan["shards"]:
        raise ValueError("Unknown shard")
    selected = rows[shard::plan["shards"]]
    for row in selected:
        if dataset.file_hash(Path(row["image"])) != row["image_sha256"]:
            raise ValueError("Frozen training image content changed")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    engine, generation = inference_engine(model, 128)
    results = out / "predictions.jsonl"
    counts = Counter()
    with results.open("x", encoding="utf-8") as stream:
        for row in selected:
            prediction = dict(id=row["id"])
            try:
                request = InferRequest(messages=[dict(role="user", content=row["prompt"])], images=[row["image"]])
                with torch.inference_mode():
                    response, = engine.infer([request], generation, use_tqdm=False)
                if isinstance(response, BaseException):
                    raise response
                choice, = response.choices
                if choice.finish_reason == "length":
                    prediction.update(status="capped")
                else:
                    prediction.update(status="ok", answer=short_answer(choice.message.content))
            except (RuntimeError, ValueError, TypeError, AttributeError) as error:
                prediction.update(status="failed", reason=type(error).__name__)
            counts[prediction["status"]] += 1
            stream.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
    dataset.write(out / "receipt.json", dict(shard=shard, planned=len(selected), counts=dict(counts), model=str(model),
                  plan_sha256=plan_sha, predictions_sha256=dataset.file_hash(results), slurm=parent+"."+step))


def gather(scope, plan_sha, model, attempts, out):
    from minicpm import wait_for_successful_step

    plan, rows = read_plan(scope, plan_sha)
    gold = dataset.read_manifest(dataset.pinned(scope, "truth.private.jsonl", plan["truth_sha256"]))
    if [r["id"] for r in rows] != [r["id"] for r in gold] or plan["shards"] != len(attempts):
        raise ValueError("Incomplete or inconsistent frozen predictions")
    index = {}
    for path in attempts:
        receipt = json.loads((path / "receipt.json").read_bytes())
        shard = receipt["shard"]
        if shard in index or not 0 <= shard < plan["shards"] or receipt["plan_sha256"] != plan_sha or receipt["model"] != str(model):
            raise ValueError("Shard receipt identity changed")
        wait_for_successful_step(receipt["slurm"])
        items = dataset.read_manifest(dataset.pinned(path, "predictions.jsonl", receipt["predictions_sha256"]))
        expected = rows[shard::plan["shards"]]
        if [r["id"] for r in items] != [r["id"] for r in expected] or len(items) != receipt["planned"]:
            raise ValueError("Missing or duplicated prediction")
        if dict(Counter(r["status"] for r in items)) != receipt["counts"]:
            raise ValueError("Prediction outcomes differ from receipt")
        index[shard] = {v["id"]: v for v in items}
    candidates, summary = [], Counter()
    for i, (row, truth) in enumerate(zip(rows, gold, strict=True)):
        pred = index[i % plan["shards"]][row["id"]]
        status = pred["status"]
        if status not in {"ok", "capped", "failed"}:
            raise ValueError("Unexpected prediction status")
        if status == "ok":
            answer = normalized(pred["answer"])
            if not answer:
                raise ValueError("Empty successful prediction")
            if answer in truth["aliases"]:
                status = "matches_source_truth"
            else:
                status = "needs_review"
                candidates.append(dict(id=row["id"], document_group=row["document_group"], image=row["image"],
                                       prompt=row["prompt"], chosen=truth["chosen"], rejected=pred["answer"]))
        summary[status] += 1
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    dataset.write_rows(out / "review-candidates.jsonl", candidates)
    dataset.write(out / "receipt.json", dict(planned=len(rows), outcomes=dict(summary), plan_sha256=plan_sha,
                  candidates_sha256=dataset.file_hash(out / "review-candidates.jsonl"),
                  preference_training_authorized=False))


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    stage = sub.add_parser("prepare")
    for name in ("project", "source", "out"):
        stage.add_argument(name, type=Path)
    stage.add_argument("--receipt-sha256", required=True)
    stage.add_argument("--train-sha256", required=True)
    stage.add_argument("--shards", type=int, default=4)
    for action in ("predict", "gather"):
        command = sub.add_parser(action)
        for name in ("scope", "model", "out"):
            command.add_argument(name, type=Path)
        command.add_argument("--plan-sha256", required=True)
        if action == "predict":
            command.add_argument("--shard", type=int, required=True)
        else:
            command.add_argument("--attempt", type=Path, action="append", required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        need_shared_storage(args.project)
        prepare(args.project.resolve(strict=True), args.source.resolve(strict=True), args.out.resolve(),
                args.receipt_sha256, args.train_sha256, args.shards)
    else:
        args.scope = args.scope.resolve(strict=True)
        args.out = args.out.resolve()
        need_shared_storage(args.scope)
        if args.out == args.scope or not args.out.is_relative_to(args.scope):
            parser.error("Output must be beneath the immutable prediction scope")
        if args.action == "predict":
            predict(args.scope, args.plan_sha256, args.model, args.shard, args.out)
        else:
            attempts = [path.resolve(strict=True) for path in args.attempt]
            if not all(path.is_relative_to(args.scope) for path in attempts):
                parser.error("Shard receipts must be beneath the immutable prediction scope")
            gather(args.scope, args.plan_sha256, args.model, attempts, args.out)


if __name__ == "__main__":
    main()
