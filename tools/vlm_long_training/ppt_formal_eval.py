"""Run and score paired PPT-01 predictions on the complete independent test set."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from random import Random
import re
import unicodedata

from ppt_editable import PROMPT, canonical, records, shared
from ppt_paired_score import item_score
from ppt_qwen_blind_predict import digest, predict


ARMS = ["base", "candidate"]
WORD = re.compile(r"[\u3400-\u9fff]|[^\W_]+", re.UNICODE)


def checked_rows(path, expected_hash):
    if digest(path) != expected_hash:
        raise ValueError(f"Frozen bytes differ for {path.name}")
    return records(path)


def public_roster(public, test_hash, media_hash, count):
    manifest = checked_rows(public / "images.jsonl", media_hash)
    media_rows = [row for row in manifest if row["split"] == "test"]
    media = {row["id"]: row["image_sha256"] for row in media_rows}
    cases = checked_rows(public / "test.jsonl", test_hash)
    ids = {row["id"] for row in cases}
    if len(cases) != count or len(ids) != count or len(media_rows) != count or media.keys() != ids:
        raise ValueError("Expected the entire unique original test roster")
    for case in cases:
        ident = case["id"]
        image = public / "images" / f"{ident}.png"
        if (not re.fullmatch(r"[0-9a-f]{24}", ident) or set(case) != {"id", "messages", "images"}
                or case["messages"] != [{"role": "user", "content": PROMPT}]
                or case["images"] != [str(image)]):
            raise ValueError("Wrong image path or answer-free prediction record")
    return cases, media


def require_checkpoint(args, root):
    base = args.base.resolve(strict=True)
    run = args.training.resolve(strict=True)
    report = run / "train-result.json"
    if not all(path.is_relative_to(root) for path in (base, run)):
        raise ValueError("Model and training paths must be on the project filesystem")
    if digest(base / "config.json") != args.base_config_sha or digest(report) != args.result_sha:
        raise ValueError("The original model configuration or training receipt differs")
    final = json.loads(report.read_bytes())
    checkpoint = Path(final["checkpoint"]).resolve(strict=True)
    update = final["parameter_update"]
    if (final["slurm"] != args.training_step or final["step"] != args.checkpoint_step
            or not checkpoint.is_relative_to(run) or checkpoint.name != f"checkpoint-{args.checkpoint_step}"
            or update["to_step"] != args.checkpoint_step or update["before"] == update["after"]
            or digest(checkpoint / "adapter_config.json") != args.adapter_config_sha
            or digest(checkpoint / "adapter_model.safetensors") != args.adapter_sha):
        raise ValueError("The candidate adapter does not bind the completed training receipt")
    return base, checkpoint


def attempt(args):
    root = args.project.resolve(strict=True)
    public = args.public.resolve(strict=True)
    out = args.output.resolve(strict=True)
    step = os.environ.get("SLURM_STEP_ID", "")
    if (os.environ.get("SLURM_JOB_ID") != args.parent or not step.isdecimal()
            or not all(path.is_relative_to(root) for path in (public, out))):
        raise ValueError("Expected an exact native Slurm step on the shared project filesystem")
    shared(out)
    base, checkpoint = require_checkpoint(args, root)
    cases, media = public_roster(public, args.test_sha, args.media_sha, args.count)
    if not 0 <= args.index < args.shards <= args.count:
        raise ValueError("Invalid shard index or count")
    selected = cases[args.index::args.shards]
    for case in selected:
        path = Path(case["images"][0])
        if not path.resolve(strict=True).is_relative_to(public) or digest(path) != media[case["id"]]:
            raise ValueError(f"Original PNG bytes changed for {case['id']}")
    target = out / f"shard-{args.index:03d}"
    target.mkdir(mode=0o700)
    hashes = predict(base, checkpoint, selected, target)
    receipt = {
        "schema": 1, "slurm": f"{args.parent}.{step}", "arms": ARMS, "cap": 1024, "gold_read": False,
        "training_step": args.training_step, "checkpoint_step": args.checkpoint_step,
        "result_sha256": args.result_sha, "adapter_sha256": args.adapter_sha,
        "base_config_sha256": args.base_config_sha, "test_sha256": args.test_sha, "media_sha256": args.media_sha,
        "index": args.index, "shards": args.shards, "total": args.count,
        "ids": [case["id"] for case in selected], "predictions_sha256": hashes,
    }
    (target / "prediction-receipt.json").write_bytes(canonical(receipt))


def text_tokens(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    separated = re.sub(r"([\u3400-\u9fff])", r" \1 ", normalized)
    return Counter(WORD.findall(separated))


def text_f1(gold, witness, verdict):
    if verdict["status"] != "ok":
        return 0.0
    raw = witness["prediction"]
    document = json.loads(raw) if isinstance(raw, str) else raw
    actual = {item["id"]: item for item in document["elements"] if item["kind"] == "text"}
    matches = expected_count = actual_count = 0
    for ref in gold["semantics"]["elements"]:
        if ref["kind"] == "text":
            expected = text_tokens(ref["text"])
            item = actual.get(ref["id"], {})
            text = item.get("text")
            got = text_tokens(text) if isinstance(text, str) else Counter()
            expected_count += expected.total()
            matches += (expected & got).total()
    for item in actual.values():
        if isinstance(item.get("text"), str):
            actual_count += text_tokens(item["text"]).total()
    return 2 * matches / (expected_count + actual_count) if expected_count + actual_count else 0.0


def paired_interval(pairs, metric):
    grouped = defaultdict(list)
    for base, candidate in pairs:
        grouped[base["family"]].append(candidate[metric] - base[metric])
    samples = [sum(values) / len(values) for _, values in sorted(grouped.items())]
    rng = Random(9026)
    deltas = sorted(sum(rng.choices(samples, k=len(samples))) / len(samples) for _ in range(2000))
    return {"family_balanced_change": sum(samples) / len(samples),
            "family_bootstrap_95": [deltas[50], deltas[1949]]}


def score(args):
    project = args.project.resolve(strict=True)
    public, gold_path, root = (item.resolve(strict=True) for item in (args.public, args.gold, args.predictions))
    output = args.output.resolve()
    if not all(item.is_relative_to(project) for item in (public, gold_path, root, output)):
        raise ValueError("Keep blind scoring input and output on the project filesystem")
    shared(output.parent)
    cases, _ = public_roster(public, args.test_sha, args.media_sha, args.count)
    witnesses = {key: {} for key in ARMS}
    expected_model = {
        "checkpoint_step": args.checkpoint_step, "training_step": args.training_step,
        "result_sha256": args.result_sha, "adapter_sha256": args.adapter_sha,
        "base_config_sha256": args.base_config_sha, "test_sha256": args.test_sha, "media_sha256": args.media_sha,
    }
    count = len(args.receipt_sha)
    if not 1 <= count <= args.count:
        raise ValueError("Expected one SHA for each predicted shard, listed in index order")
    slurm_steps = set()
    for index, receipt_hash in enumerate(args.receipt_sha):
        source = root / f"shard-{index:03d}"
        receipt_path = source / "prediction-receipt.json"
        if digest(receipt_path) != receipt_hash:
            raise ValueError("Prediction receipt is not the original frozen receipt")
        receipt = json.loads(receipt_path.read_bytes())
        ids = [case["id"] for case in cases[index::count]]
        expected = dict(expected_model, schema=1, arms=ARMS, cap=1024, gold_read=False, index=index,
                        shards=count, total=args.count, ids=ids)
        if any(receipt.get(key) != value for key, value in expected.items()) or receipt["gold_read"] is not False:
            raise ValueError(f"Mismatched prediction receipt for shard {index}")
        slurm_steps.add(receipt["slurm"])
        for arm in ARMS:
            observed = checked_rows(source / f"{arm}.jsonl", receipt["predictions_sha256"][arm])
            indexed = {row["id"]: row for row in observed}
            if len(indexed) != len(observed) or not indexed.keys() <= set(ids):
                raise ValueError(f"Duplicate or foreign prediction in {arm} shard {index}")
            witnesses[arm].update(indexed)
    gold_rows = checked_rows(gold_path, args.gold_sha)
    gold = {row["id"]: row for row in gold_rows}
    families = {row["family"] for row in gold_rows}
    if (len(gold_rows) != args.count or len(gold) != args.count
            or {row["split"] for row in gold_rows} != {"test"} or len(families) != args.families
            or gold.keys() != {case["id"] for case in cases}):
        raise ValueError("The blinded test and private gold rosters no longer match")
    per_arm = {}
    summaries = {}
    metrics = ("format", "editable", "detail_exact", "exact_slide", "bbox_iou", "content", "style", "text_f1")
    for arm in ARMS:
        rows = []
        for case in cases:
            ref = gold[case["id"]]
            witness = witnesses[arm].get(case["id"])
            item = item_score(ref, witness, args.font)
            item["text_f1"] = text_f1(ref, witness, item)
            rows.append(item)
        per_arm[arm] = rows
        summaries[arm] = {key: sum(item[key] for item in rows) / args.count for key in metrics}
        summaries[arm]["outcomes"] = dict(Counter(item["status"] for item in rows))
        summaries[arm]["rows_with_overflow"] = sum(item["overflow"] > 0 for item in rows)
        summaries[arm]["rows_with_overlap"] = sum(item["overlap"] > 0 for item in rows)
        summaries[arm]["types"] = {
            kind: {"planned": sum(item["expected_detail"] == kind for item in rows),
                   "exact": sum(item["expected_detail"] == kind and item["detail_exact"] == 1 for item in rows)}
            for kind in ("table", "bar")
        }
    pairs = list(zip(per_arm["base"], per_arm["candidate"], strict=True))
    report = dict(schema=1, planned=args.count, families=len(families), gold_sha256=args.gold_sha,
                  predictions_sha256=args.receipt_sha, native_steps=sorted(slurm_steps), **expected_model,
                  paired={metric: paired_interval(pairs, metric) for metric in
                          ("editable", "text_f1", "exact_slide", "detail_exact", "bbox_iou")},
                  summaries=summaries)
    with output.open("xb") as stream:
        stream.write(canonical(dict(report, per_arm=per_arm)))
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    infer = sub.add_parser("predict")
    judge = sub.add_parser("score")
    for phase in (infer, judge):
        for name in ("project", "public", "output"):
            phase.add_argument(name, type=Path)
        for name in ("base-config-sha", "result-sha", "adapter-sha", "training-step", "test-sha", "media-sha"):
            phase.add_argument(f"--{name}", required=True)
        phase.add_argument("--checkpoint-step", type=int, default=384)
        phase.add_argument("--count", type=int, default=1000)
    for name in ("base", "training"):
        infer.add_argument(name, type=Path)
    for name in ("parent", "adapter-config-sha"):
        infer.add_argument(f"--{name}", required=True)
    infer.add_argument("--index", type=int, default=0)
    infer.add_argument("--shards", type=int, default=1)
    for name in ("gold", "predictions", "font"):
        judge.add_argument(name, type=Path)
    judge.add_argument("--receipt-sha", nargs="+", required=True)
    judge.add_argument("--gold-sha", required=True)
    judge.add_argument("--families", type=int, default=12)
    args = parser.parse_args()
    if args.phase == "predict":
        attempt(args)
    else:
        print(canonical(score(args)).decode().strip())


if __name__ == "__main__":
    main()
