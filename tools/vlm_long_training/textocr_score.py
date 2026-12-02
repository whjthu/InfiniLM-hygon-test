"""Score paired TextOCR grid predictions against the separately frozen gold file."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import unicodedata


def read_index(path):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["id"]
            if not isinstance(key, str) or not key or key in rows:
                raise ValueError("Invalid or duplicate row id")
            rows[key] = row
    return rows


def word(obj):
    if not isinstance(obj, dict) or set(obj) != {"text", "bbox"}:
        raise ValueError("Invalid word keys")
    x1, y1, x2, y2 = obj["bbox"]
    if any(type(value) is not int for value in (x1, y1, x2, y2)) or not (
        0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000
    ):
        raise ValueError("Invalid word extent")
    text = unicodedata.normalize("NFC", obj["text"]).strip()
    if not text:
        raise ValueError("Missing transcription")
    return text, (x1, y1, x2, y2)


def overlap(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection * 2 >= union


def match(truth, predicted):
    edges = [[i for i, (text, box) in enumerate(truth) if text == candidate and overlap(coords, box)]
             for candidate, coords in predicted]
    matched = {}

    def assign(candidate, visited):
        for reference in edges[candidate]:
            if reference in visited:
                continue
            visited.add(reference)
            if reference not in matched or assign(matched[reference], visited):
                matched[reference] = candidate
                return True
        return False

    for index in range(len(predicted)):
        assign(index, set())
    return len(matched)


def predictions(raw):
    if raw is None:
        return [], "missing"
    if raw.get("finish_reason") in {"length", "abort", "error"}:
        return [], "failed_generation"
    try:
        payload = json.loads(raw["text"])
        if not isinstance(payload, list) or len(payload) > 12:
            raise ValueError("Invalid output size")
        return [word(obj) for obj in payload], "parsed"
    except (ValueError, TypeError, KeyError):
        return [], "invalid_format"


def tally(gold, output):
    if set(output) - set(gold):
        raise ValueError("Prediction contains ids outside the frozen test set")
    totals = defaultdict(lambda: [0, 0, 0])
    outcomes = Counter()
    for key, row in gold.items():
        if not key.startswith(row["image_id"] + ":"):
            raise ValueError("Invalid gold group")
        truth = [word(reference) for reference in row["words"]]
        predicted, state = predictions(output.get(key))
        tp = match(truth, predicted)
        totals[row["image_id"]][0] += tp
        totals[row["image_id"]][1] += len(predicted) - tp
        totals[row["image_id"]][2] += len(truth) - tp
        outcomes[state] += 1
    return totals, outcomes


def f1(tp, fp, fn):
    total = 2 * tp + fp + fn
    return 2 * tp / total if total else 0


def combine(source, groups):
    result = [0, 0, 0]
    for group in groups:
        for index, count in enumerate(source[group]):
            result[index] += count
    return result


def report(gold, base, adapted):
    counts0, outcomes0 = tally(gold, base)
    counts1, outcomes1 = tally(gold, adapted)
    groups = sorted(counts0)
    if len(groups) < 1000 or len(gold) != len(groups) * 16:
        raise ValueError("Expected at least 1000 images with 16 blind regions each")
    for group in groups:
        if any(f"{group}:{y},{x}" not in gold for y in range(1, 5) for x in range(1, 5)):
            raise ValueError("A blind image lacks an expected grid region")
    rng = random.Random(20261202)
    delta = []
    for _ in range(1000):
        sample = rng.choices(groups, k=len(groups))
        delta.append(f1(*combine(counts1, sample)) - f1(*combine(counts0, sample)))
    delta.sort()
    base_f1, adapter_f1 = (f1(*combine(arm, groups)) for arm in (counts0, counts1))
    return {"images": len(groups), "regions": len(gold),
            "baseline": {"f1": base_f1, "outcomes": outcomes0}, "adapter": {"f1": adapter_f1, "outcomes": outcomes1},
            "f1_delta": adapter_f1 - base_f1, "delta_ci95": [delta[25], delta[974]],
            "capped_scope_words_excluded": sum(row["words_over_limit"] for row in gold.values()),
            "primary_gate_pass": adapter_f1 - base_f1 >= 0.04 and delta[25] > 0 and
                                 (1 - outcomes1["parsed"] / len(gold)) <= 0.01}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--gold-sha256", required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    args = parser.parse_args()
    with args.gold.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != args.gold_sha256:
            parser.error("Blinded gold hash differs")
    print(json.dumps(report(read_index(args.gold), read_index(args.baseline), read_index(args.adapter))))


if __name__ == "__main__":
    main()
