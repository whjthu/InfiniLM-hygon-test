"""Validate DTD split-1 joint supervision and score same-image texture predictions."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
import statistics
from tempfile import TemporaryDirectory


RELEASE = "dtd-joint-texture-attributes-v1"
PIN = "afc2dbf28e1bcf2a0e3f6c22a49615c93404a17dd2e2e37621d6d50de0077b34"
COUNTS = {"train": 1874, "dev": 1872, "test": 1877}
JOINT_ANNOTATIONS = 892
HEX = re.compile(r"[0-9a-f]{64}")
SCHEMA = "codebench.dtd-texture-experiment/v1"
SOURCE_PROMPT = "<image>\nList the visual texture attributes that describe this image. Return a JSON list of attributes."


def fingerprint(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pin(path, digest):
    if not isinstance(digest, str) or not HEX.fullmatch(digest) or fingerprint(path) != digest:
        raise ValueError(f"Frozen file changed: {path.name}")
    return path


def read(path):
    return json.loads(path.read_bytes())


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"


def jsonl(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("JSONL items must be objects")
            yield row


def write(path, records):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        for record in records:
            stream.write(encode(record))


def unique(records):
    indexed = {}
    for item in records:
        ident = item["id"]
        if not isinstance(ident, str) or not HEX.fullmatch(ident) or ident in indexed:
            raise ValueError("Expected unique SHA-256 image identities")
        indexed[ident] = item
    return indexed


def labels(values, vocab, *, empty=False):
    if (type(values) is not list or (not values and not empty)
            or any(not isinstance(label, str) or label not in vocab for label in values)
            or len(values) != len(set(values))):
        raise ValueError("Labels must be a unique JSON list from the frozen vocabulary")
    return frozenset(values)


def release_metadata(folder):
    receipt = read(pin(folder / "receipt.json", PIN))
    vocabulary = receipt["vocabulary"]
    if (receipt["schema"] != "hygon.dtd-joint-supervision/v1" or receipt["version_id"] != RELEASE
            or receipt["official_partition"] != 1 or receipt["formal_training_authorized"] is not False
            or receipt["label_policy"] != "Only publisher-listed positive attributes. Missing attributes remain unknown."
            or len(vocabulary) != 47 or vocabulary != sorted(set(vocabulary))
            or any(not re.fullmatch(r"[a-z]+(?:-[a-z]+)*", value) for value in vocabulary)):
        raise ValueError("The publisher material, label semantics or original use decision differ")
    if sum(receipt["joint_attribute_photos"].values()) != JOINT_ANNOTATIONS:
        raise ValueError("Joint annotation count differs from the original release")
    for split, count in COUNTS.items():
        if receipt["counts"][split] != dict(rows=count, groups=count):
            raise ValueError("The original deduplicated partition sizes differ")
    return receipt


def output_pin(folder, receipt, name):
    info = receipt["outputs"][name]
    actual = folder / name
    if (actual.parent != folder or actual.resolve(strict=True) != actual or str(actual) != info["path"]
            or actual.stat().st_size != info["bytes"]):
        raise ValueError(f"The source release path or size differs: {name}")
    return pin(actual, info["sha256"])


def split_rows(folder, receipt, split, seen):
    path = output_pin(folder, receipt, split + ".jsonl")
    vocabulary = frozenset(receipt["vocabulary"])
    prompts, truth = [], {}
    for item in unique(jsonl(path)).values():
        ident = item["id"]
        image = folder / "images" / (ident + ".jpg")
        if (ident in seen or item["split"] != split or item["group"] != ident
                or item["images"] != [str(image)] or image.resolve(strict=True) != image):
            raise ValueError("Image names or split-to-content independence differ")
        pin(image, ident)
        seen.add(ident)
        docs = item["messages"]
        roles = ["user"] if split == "test" else ["user", "assistant"]
        if [row["role"] for row in docs] != roles or docs[0]["content"] != SOURCE_PROMPT:
            raise ValueError("Supervised or answer-free publisher input is malformed")
        if split != "test":
            truth[ident] = labels(json.loads(docs[1]["content"]), vocabulary)
        prompts.append({"id": ident, "images": [str(image)]})
    if len(prompts) != receipt["counts"][split]["rows"]:
        raise ValueError("Publisher denominators differ")
    if split != "test" and sum(len(tags) > 1 for tags in truth.values()) != receipt["joint_attribute_photos"][split]:
        raise ValueError("Observed supervised multilabel count differs")
    return prompts, truth


def vocabulary_prompt(vocab):
    return ("<image>\nList every applicable visual texture attribute using only this vocabulary: "
            + ", ".join(vocab) + ". Return a JSON array of attribute names in vocabulary order.")


def f1(truth, prediction):
    return 2 * len(truth & prediction) / (len(truth) + len(prediction))


def prior(train, dev, vocabulary):
    frequency = Counter(label for tags in train.values() for label in tags)
    order = sorted(vocabulary, key=lambda label: (-frequency[label], label))
    candidates = {}
    for k in range(1, 6):
        prediction = frozenset(order[:k])
        candidates[str(k)] = statistics.fmean(f1(tags, prediction) for tags in dev.values())
    k = max(range(1, 6), key=lambda k: (candidates[str(k)], -k))
    return {"kind": "training_frequency_prior", "selected_k": k, "labels": order[:k],
            "train_frequency": {key: frequency[key] for key in vocabulary}, "dev_sample_f1_by_k": candidates}


def formatted(items, truth, text):
    for item in items:
        ident = item["id"]
        docs = [{"role": "user", "content": text}]
        if ident in truth:
            docs.append({"role": "assistant", "content": json.dumps(sorted(truth[ident]), separators=(",", ":"))})
        yield {"id": ident, "images": item["images"], "messages": docs}


def prepare(folder, output):
    receipt = release_metadata(folder)
    if output.exists():
        raise ValueError("Choose an unused output directory")
    vocabulary = receipt["vocabulary"]
    seen, splits = set(), {}
    for name in COUNTS:
        splits[name] = split_rows(folder, receipt, name, seen)
    text = vocabulary_prompt(vocabulary)
    with TemporaryDirectory(dir=output.parent, prefix=".dtd-prepared-") as temp:
        stage = Path(temp) / "prepared"
        stage.mkdir(mode=0o700)
        candidates = {}
        for split, (items, truth) in splits.items():
            filename = "test-prompts.jsonl" if split == "test" else split + ".jsonl"
            target = stage / filename
            write(target, formatted(items, truth, text))
            candidates[filename] = fingerprint(target)
            if split == "dev":
                dev_prompts = stage / "dev-prompts.jsonl"
                write(dev_prompts, formatted(items, {}, text))
                candidates[dev_prompts.name] = fingerprint(dev_prompts)
        plan = {"schema": SCHEMA, "release": RELEASE, "publisher_receipt_sha256": PIN,
                "files": candidates, "rows": COUNTS, "vocabulary": vocabulary,
                "joint_attribute_photos": receipt["joint_attribute_photos"],
                "prior": prior(splits["train"][1], splits["dev"][1], vocabulary),
                "gold_sha256": receipt["outputs"]["gold.private.jsonl"]["sha256"],
                "publisher_index_sha256": receipt["outputs"]["archive-index.private.jsonl"]["sha256"],
                "gold_read": False, "publisher_private_index_read": False, "formal_training_authorized": False,
                "license": receipt["license"], "individual_photo_rights_verified": False,
                "split_isolation": receipt["split_isolation"], "label_policy": receipt["label_policy"]}
        write(stage / "input-receipt.json", [plan])
        stage.rename(output)
    return plan


def prediction(item, vocab):
    if item is None:
        return frozenset(), "missing"
    status = item["status"]
    if status in ("cap", "failed"):
        return frozenset(), status
    if status != "ok":
        raise ValueError("Unrecognized prediction status")
    try:
        return labels(json.loads(item["prediction"]), vocab, empty=True), "ok"
    except (ValueError, TypeError):
        return frozenset(), "invalid_label_list"


def metrics(gold, choices, outcome, vocab):
    support, hits, selected = Counter(), Counter(), Counter()
    totals, per_sample, positive_recall, joint = Counter(outcome.values()), [], [], []
    for ident, expected in gold.items():
        predicted = choices[ident]
        support.update(expected)
        hits.update(expected & predicted)
        selected.update(predicted)
        per_sample.append(f1(expected, predicted))
        positive_recall.append(len(expected & predicted) / len(expected))
        if len(expected) > 1:
            joint.append(per_sample[-1])
    measures = {}
    for tag in vocab:
        denom = support[tag] + selected[tag]
        measures[tag] = {"recorded_positive_count": support[tag], "predicted": selected[tag], "match": hits[tag],
                         "recorded_label_f1": 2 * hits[tag] / denom if denom else None,
                         "recorded_positive_recall": hits[tag] / support[tag] if support[tag] else None}
    scores = [value["recorded_label_f1"] for value in measures.values() if value["recorded_positive_count"]]
    mass = sum(support.values()) + sum(selected.values())
    return {"rows": len(gold), "sample_recorded_label_f1": statistics.fmean(per_sample),
            "micro_recorded_label_f1": 2 * sum(hits.values()) / mass,
            "macro_recorded_label_f1": statistics.fmean(scores),
            "sample_recorded_positive_recall": statistics.fmean(positive_recall),
            "exact_recorded_set_rate": per_sample.count(1) / len(gold),
            "missing_or_failed_rate": 1 - totals["ok"] / len(gold),
            "joint_rows": len(joint), "joint_sample_recorded_label_f1": statistics.fmean(joint) if joint else None,
            "by_attribute": measures, "status": dict(totals)}


def interval(gold, control, candidate, iterations=2000):
    effects = [f1(truth, candidate[ident]) - f1(truth, control[ident]) for ident, truth in gold.items()]
    rng = Random(20261204)
    estimates = sorted(statistics.fmean(rng.choices(effects, k=len(effects))) for _ in range(iterations))
    return {"delta": statistics.fmean(effects), "image_paired_95_ci": [estimates[int(.025 * iterations)],
            estimates[int(.975 * iterations)]], "bootstrap_iterations": iterations}


def score(folder, prepared, prep_sha, model_arms, *, split="test"):
    receipt = release_metadata(folder)
    plan = read(pin(prepared / "input-receipt.json", prep_sha))
    if (plan["schema"] != SCHEMA or plan["publisher_receipt_sha256"] != PIN or plan["gold_read"] is not False
            or plan["vocabulary"] != receipt["vocabulary"] or plan["rows"] != COUNTS):
        raise ValueError("Model evaluation needs the exact answer-free experiment receipt")
    if split not in ("dev", "test"):
        raise ValueError("Evaluation requires a fixed development or blind partition")
    prompt_name = f"{split}-prompts.jsonl"
    rows = unique(jsonl(pin(prepared / prompt_name, plan["files"][prompt_name])))
    vocab = frozenset(plan["vocabulary"])
    predictions, statuses, tensor_digests = {}, {}, {}
    if len({name for name, *_ in model_arms}) != len(model_arms) or any(name == "train_prior" for name, *_ in model_arms):
        raise ValueError("Model arm names must be unique and distinct from the baseline")
    for name, path, prediction_sha in model_arms:
        records = unique(jsonl(pin(Path(path), prediction_sha)))
        if records.keys() - rows.keys():
            raise ValueError("Model prediction lies outside the frozen partition")
        predictions[name], statuses[name] = {}, {}
        for ident in rows:
            item = records.get(ident)
            found, status = prediction(item, vocab)
            if item and item["status"] == "ok":
                digest = item.get("input_sha256")
                if not isinstance(digest, str) or not HEX.fullmatch(digest) or tensor_digests.setdefault(ident, digest) != digest:
                    raise ValueError("Model arms must report the same image/prompt input digest")
            predictions[name][ident], statuses[name][ident] = found, status
    if split == "test":
        original = output_pin(folder, receipt, "gold.private.jsonl")
        gold_records = unique(jsonl(pin(original, plan["gold_sha256"])))
        gold = {ident: labels(row["attributes"], vocab) for ident, row in gold_records.items()}
    else:
        original = output_pin(folder, receipt, "dev.jsonl")
        gold = {ident: labels(json.loads(row["messages"][1]["content"]), vocab)
                for ident, row in unique(jsonl(original)).items()}
    if len(gold) != COUNTS[split] or gold.keys() != rows.keys():
        raise ValueError("References do not bind to the exact frozen prompts")
    if sum(len(tags) > 1 for tags in gold.values()) != plan["joint_attribute_photos"][split]:
        raise ValueError("The original partition's multilabel count differs")
    baseline = labels(plan["prior"]["labels"], vocab)
    predictions["train_prior"] = dict.fromkeys(gold, baseline)
    statuses["train_prior"] = dict.fromkeys(gold, "ok")
    summaries = {name: metrics(gold, choices, statuses[name], plan["vocabulary"]) for name, choices in predictions.items()}
    names = ["train_prior", *(name for name, _, _ in model_arms)]
    paired = [{"control": control, "candidate": candidate, **interval(gold, predictions[control], predictions[candidate])}
              for i, control in enumerate(names) for candidate in names[i + 1:]]
    return {"schema": SCHEMA, "partition": split, "rows": len(gold), "images_with_native_input_digest": len(tensor_digests),
            "label_semantics": "Overlap and recall against recorded positives. Unrecorded attributes are unknown.",
            "bootstrap_unit": "deduplicated image, without publisher photographer grouping",
            "summary": summaries, "paired": paired, "gold_read": split == "test", "publisher_private_index_read": False,
            "prediction_artifacts": {name: digest for name, _, digest in model_arms},
            "formal_training_authorized": False}


def main():
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    build = actions.add_parser("prepare")
    build.add_argument("release", type=Path)
    build.add_argument("output", type=Path)
    evaluate = actions.add_parser("score")
    evaluate.add_argument("release", type=Path)
    evaluate.add_argument("prepared", type=Path)
    evaluate.add_argument("--receipt-sha", required=True)
    evaluate.add_argument("--split", choices=("dev", "test"), default="test")
    evaluate.add_argument("--arm", nargs=3, action="append", default=[], metavar=("NAME", "PREDICTIONS", "SHA256"))
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.release.name != RELEASE:
        parser.error("The release path must designate the original DTD joint texture version")
    if args.action == "prepare":
        result = prepare(args.release.resolve(strict=True), args.output.resolve())
        print(encode({"state": "DATA_AND_PRIOR_PREPARED", "rows": result["rows"], "gold_read": False,
                      "receipt_sha256": fingerprint(args.output / "input-receipt.json")}), end="")
    else:
        report = score(args.release.resolve(strict=True), args.prepared, args.receipt_sha, args.arm, split=args.split)
        write(args.output, [report])
        print(encode({"state": "SCORED", "rows": report["rows"], "sha256": fingerprint(args.output)}), end="")


if __name__ == "__main__":
    main()
