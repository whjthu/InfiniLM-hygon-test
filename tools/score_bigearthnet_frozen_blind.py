"""Score frozen BigEarthNet ridge predictions on the exact geographic holdout."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import isfinite
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory


ARMS = ("optical", "optical_radar")
SPLITS = ("train", "dev", "test")
TEST_GROUPS = 5
THRESHOLD = 0.5


def pin(path, expected=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular frozen input: {path.name}")
    h = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"Frozen bytes changed: {path.name}")
    return digest


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def document(data):
    return json.loads(data, object_pairs_hook=unique_object)


def jsonl(path):
    return [document(raw) for raw in path.read_bytes().splitlines() if raw.strip()]


def labels(row):
    values = row["labels"]
    if (not isinstance(values, list) or not values
            or not all(isinstance(value, str) and value.strip() for value in values)
            or len(set(values)) != len(values)):
        raise ValueError("Invalid reference label set")
    return set(values)


def manifest_rows(release, receipt):
    roster, groups, observed_ids, seen_groups = {}, {}, set(), set()
    for split in SPLITS:
        count = receipt["counts"][split]["rows"]
        name = split + ".jsonl"
        path = release / name
        pin(path, receipt["outputs"][name]["sha256"])
        rows = jsonl(path)
        split_ids = {row["id"] for row in rows}
        split_groups = {row["spatial_group"] for row in rows}
        if (len(rows) != count or len(split_ids) != count or observed_ids & split_ids or seen_groups & split_groups
                or any(row["split"] != split for row in rows)
                or not all(isinstance(value, str) and value.strip() for value in split_ids | split_groups)
                or receipt["counts"][split] != {"rows": count, "groups": len(split_groups)}):
            raise ValueError("Wrong cohort size, duplicated sample or leaking geography")
        roster[split] = rows
        groups[split] = split_groups
        observed_ids.update(split_ids)
        seen_groups.update(split_groups)
    if len(groups["test"]) != TEST_GROUPS or any({"labels", "reference_map"} & row.keys() for row in roster["test"]):
        raise ValueError("Expected exactly five blind geography groups and no labels in the prediction roster")
    return roster, groups


def read_predictions(path, ids, taxonomy):
    received, status = {}, {}
    invalid_lines, extraneous = 0, 0
    for raw in path.read_bytes().splitlines():
        if not raw.strip():
            continue
        try:
            row = document(raw)
        except (ValueError, UnicodeError):
            invalid_lines += 1
            continue
        ident = row.get("id") if isinstance(row, dict) else None
        if not isinstance(ident, str) or ident not in ids:
            extraneous += 1
            continue
        if ident in status:
            status[ident] = "duplicate"
            received.pop(ident, None)
            continue
        scores = row.get("scores")
        if (not isinstance(scores, dict) or scores.keys() != taxonomy
                or not all(type(value) in (int, float) and (type(value) is int or isfinite(value))
                           for value in scores.values())):
            status[ident] = "invalid_scores"
            continue
        received[ident] = {name for name, score in scores.items() if score >= THRESHOLD}
        status[ident] = "ok"
    for ident in ids - status.keys():
        status[ident] = "missing"
    return received, status, {"invalid_json_lines": invalid_lines, "out_of_roster_rows": extraneous}


def macro_f1(ids, truth, predicted):
    true_positives, false_positives, false_negatives, support = (Counter() for _ in range(4))
    for ident in ids:
        expected = truth[ident]
        actual = predicted.get(ident, set())
        true_positives.update(expected & actual)
        false_positives.update(actual - expected)
        false_negatives.update(expected - actual)
        support.update(expected)
    per_class = {}
    for name, count in sorted(support.items()):
        tp, fp, fn = true_positives[name], false_positives[name], false_negatives[name]
        per_class[name] = dict(support=count, tp=tp, fp=fp, fn=fn, f1=2*tp/(2*tp+fp+fn))
    metric = sum(row["f1"] for row in per_class.values()) / len(per_class)
    return metric, per_class


def assess(release, receipt_sha, baseline, baseline_sha, gold_name):
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+\.jsonl", gold_name):
        raise ValueError("Gold filename is outside the pinned release")
    receipt_path = release / "receipt.json"
    pin(receipt_path, receipt_sha)
    receipt = document(receipt_path.read_bytes())
    baseline_path = baseline / "result.json"
    pin(baseline_path, baseline_sha)
    prior = document(baseline_path.read_bytes())
    expected = {split: receipt["counts"][split]["rows"] for split in SPLITS}
    if (prior["schema"] != 1 or prior["input_sha256"] != receipt_sha or prior["counts"] != expected
            or prior["threshold"] != THRESHOLD or prior["blind_scored"] is not False or prior["device"] != "CPU"
            or prior["prediction_sha256"].keys() != set(ARMS)):
        raise ValueError("Baseline result is not the frozen optical/radar run")
    prediction_paths = {arm: baseline / f"blind-{arm}.jsonl" for arm in ARMS}
    for arm, path in prediction_paths.items():
        pin(path, prior["prediction_sha256"][arm])
    roster, groups = manifest_rows(release, receipt)
    test = {row["id"]: row["spatial_group"] for row in roster["test"]}
    taxonomy = set().union(*(labels(row) for row in roster["train"]))
    predictions = {arm: read_predictions(path, test.keys(), taxonomy) for arm, path in prediction_paths.items()}
    # Gold opens only after the prediction files, threshold, train taxonomy, and blind sample identities are bound.
    gold_path = release / gold_name
    gold_sha = receipt["outputs"][gold_name]["sha256"]
    pin(gold_path, gold_sha)
    gold = jsonl(gold_path)
    group_mismatch = any(row.get("spatial_group", test.get(row["id"])) != test.get(row["id"]) for row in gold)
    if len(gold) != len(test) or {row["id"] for row in gold} != test.keys() or group_mismatch:
        raise ValueError("Gold must cover every frozen ID and agree with its geography")
    truth = {row["id"]: labels(row) for row in gold}
    named_groups = {name: f"g{i:02d}" for i, name in enumerate(sorted(groups["test"]), 1)}
    group_ids = {public: sorted(ident for ident, group in test.items() if group == real)
                 for real, public in named_groups.items()}
    score_rows = {}
    for arm, (received, statuses, diagnostics) in predictions.items():
        overall, per = macro_f1(sorted(test), truth, received)
        per_group = {g: {"plots": len(ids), "macro_f1": macro_f1(ids, truth, received)[0],
                         "status": dict(Counter(statuses[ident] for ident in ids))}
                     for g, ids in group_ids.items()}
        score_rows[arm] = {"macro_f1": overall, "by_class": per, "by_geography": per_group,
                           "status": dict(Counter(statuses.values())), **diagnostics}
    base, radar = (score_rows[arm] for arm in ARMS)
    deltas = [radar["by_geography"][g]["macro_f1"]-base["by_geography"][g]["macro_f1"] for g in group_ids]
    five_group_bootstrap = sorted(sum(sample)/TEST_GROUPS for sample in product(deltas, repeat=TEST_GROUPS))
    n = len(five_group_bootstrap)
    unreadable = any(result["status"].get("ok", 0) != len(test)
                     or result["invalid_json_lines"] or result["out_of_roster_rows"] for result in score_rows.values())
    return {
        "schema": 1, "scope": "fixed low-resource geographically held-out sensor comparison",
        "threshold": THRESHOLD, "plots": len(test), "geographic_groups": len(group_ids),
        "group_sizes": {g: len(ids) for g, ids in group_ids.items()},
        "unseen_training_labels": sorted(set().union(*truth.values()) - taxonomy),
        "arms": score_rows, "delta_macro_f1": radar["macro_f1"]-base["macro_f1"],
        "group_equal_weight_delta": sum(deltas)/TEST_GROUPS,
        "group_equal_weight_exact_bootstrap_ci95": [five_group_bootstrap[int(.025*n)], five_group_bootstrap[int(.975*n)]],
        "group_bootstrap_resamples": n, "group_count_limits_inference": True,
        "prediction_integrity_issues": unreadable,
        "invalid_row_rule": "Missing, malformed or duplicate predictions contribute empty predicted labels. Keep all reference plots.",
        "macro_denominator": "Every label with observed blind gold support, including labels never seen in training.",
        "input_pins": {"receipt_sha256": receipt_sha, "baseline_result_sha256": baseline_sha,
                       "predictions": prior["prediction_sha256"], "test_gold_sha256": gold_sha}
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--baseline-sha256", required=True)
    parser.add_argument("--gold-file", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = assess(args.release, args.receipt_sha256, args.baseline, args.baseline_sha256, args.gold_file)
    if args.output:
        with TemporaryDirectory(dir=args.output.parent, prefix=".bigearth-blind-") as folder:
            target = Path(folder) / "score.json"
            with target.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.link(target, args.output)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
