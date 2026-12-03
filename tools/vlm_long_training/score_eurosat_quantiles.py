"""Score two spectral index quantile sequences with explicit coverage and missing penalties."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path


TARGETS = ("ndvi", "ndwi_green_nir")
DISPOSITIONS = ("ok", "cap", "failed")
INVALID_PENALTY = 2.0


def records(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"Frozen input differs: {path.name}")
    return [json.loads(line) for line in raw.splitlines() if line]


def quantiles(doc):
    if not isinstance(doc, dict) or set(doc) != set(TARGETS):
        raise ValueError("Expected two indices")
    flat = []
    for field in TARGETS:
        row = doc[field]
        if not isinstance(row, list) or len(row) != 3 or any(
                type(x) not in (int, float) or not math.isfinite(x) or not -1 <= x <= 1 for x in row):
            raise ValueError("Expected three finite quantiles in [-1, 1]")
        if row != sorted(row):
            raise ValueError("Expected a nondecreasing sequence of quantiles")
        flat.extend(row)
    return flat


def parse(answer):
    def unique(pairs):
        parsed = dict(pairs)
        if len(parsed) != len(pairs):
            raise ValueError("Repeated numeric field")
        return parsed

    return quantiles(json.loads(answer, object_pairs_hook=unique))


def score(references, geographic_groups, predictions, constant):
    actual = {}
    for row in predictions:
        ident = row["question_id"]
        if ident not in references or ident in actual or row["status"] not in DISPOSITIONS:
            raise ValueError("Unexpected, repeated or malformed prediction row")
        actual[ident] = row
    state = Counter()
    grouped = defaultdict(list)
    for ident, reference in references.items():
        row = actual.get(ident)
        disposition = "missing" if row is None else row["status"]
        numeric = None
        if disposition == "ok":
            try:
                numeric = parse(row["answer"])
            except (ValueError, TypeError, KeyError):
                disposition = "invalid"
        state[disposition] += 1
        predicted = [abs(a - b) for a, b in zip(numeric, reference, strict=True)] if numeric is not None else [INVALID_PENALTY] * 6
        control = [abs(a - b) for a, b in zip(constant, reference, strict=True)]
        grouped[geographic_groups[ident]].append((predicted, control))
    metrics = {}
    for i, field in enumerate(TARGETS):
        for j, percentile in enumerate((10, 50, 90)):
            k = i * 3 + j
            metrics[f"{field}_p{percentile}"] = {
                name: sum(sum(pair[arm][k] for pair in group) / len(group)
                          for group in grouped.values()) / len(grouped)
                for arm, name in enumerate(("candidate_macro_mae", "train_median_macro_mae"))
            }
    return dict(rows=len(references), geographic_groups=len(grouped), dispositions=dict(state),
                candidate_malformed_or_failed_fraction=1 - state["ok"] / len(references),
                invalid_penalty=INVALID_PENALTY, metrics=metrics)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("prepared_receipt", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--predictions-sha256", required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    args = parser.parse_args()
    frozen, = records(args.release/"receipt.json", args.release_sha256)
    prepared, = records(args.prepared_receipt, args.prepared_sha256)
    ref_name = "dev.jsonl" if args.split == "dev" else "gold.private.jsonl"
    ref = records(args.release/ref_name, frozen["outputs"][ref_name]["sha256"])
    refs = {row["id"]: quantiles({name: row[name] for name in TARGETS}) for row in ref}
    assets = records(args.release/"assets.private.jsonl", frozen["outputs"]["assets.private.jsonl"]["sha256"])
    groups = {row["id"]: row["group"] for row in assets if row["split"] == args.split}
    if (len(refs) != len(ref) or refs.keys() != groups.keys() or len(refs) != frozen["counts"][args.split]["rows"]
            or len(set(groups.values())) != frozen["counts"][args.split]["groups"]):
        raise ValueError("Frozen geography or selected split denominator differs")
    prediction_rows = records(args.predictions, args.predictions_sha256)
    result = score(refs, groups, prediction_rows, prepared["training_median_control"])
    print(json.dumps(dict(split=args.split, **result), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
