"""Score a fixed public classification holdout against matched native engine predictions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata

from public_classification_run import pinned, under


def text(value):
    if not isinstance(value, str):
        raise ValueError("Expected a text label")
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def indexed(path, key):
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            ident = record[key]
            if not isinstance(ident, str) or not ident or ident in records:
                raise ValueError("Missing or repeated example ID")
            records[ident] = record
    return records


def evaluate(gold, predictions, plan_sha, checkpoint_sha):
    if set(predictions) - set(gold):
        raise ValueError("Prediction file contains an input outside the frozen split")
    labels = set(gold.values())
    support, expected, true_positive, dispositions = Counter(gold.values()), Counter(), Counter(), Counter()
    correctness = {}
    for ident, label in gold.items():
        row = predictions.get(ident)
        result = None
        if row is None:
            dispositions["missing"] += 1
        else:
            if row["checkpoint_sha256"] != checkpoint_sha or row["plan_sha256"] != plan_sha:
                raise ValueError("Prediction checkpoint or blind plan changed")
            status = row["status"]
            if status not in {"ok", "cap", "failed"}:
                raise ValueError("Unexpected native prediction disposition")
            if status == "ok":
                answer = text(row["answer"])
                if answer in labels:
                    result = answer
                    expected[result] += 1
                else:
                    status = "out_of_vocabulary"
            dispositions[status] += 1
        correctness[ident] = result == label
        if correctness[ident]:
            true_positive[label] += 1
    per_class = {
        label: {"support": support[label], "recall": true_positive[label] / support[label],
                "f1": 2 * true_positive[label] / (support[label] + expected[label])}
        for label in sorted(labels)
    }
    return {"exact_match": sum(correctness.values()) / len(gold), "correct": sum(correctness.values()),
            "macro_f1": sum(value["f1"] for value in per_class.values()) / len(per_class),
            "per_class": per_class, "dispositions": dict(dispositions)}, correctness


def score(gold, baseline, candidate, plan_sha, baseline_sha, candidate_sha):
    if not gold or len(set(gold.values())) < 2 or "" in gold.values() or baseline_sha == candidate_sha:
        raise ValueError("Expected two distinct arms and a nonempty classification blind set")
    left, left_outcomes = evaluate(gold, baseline, plan_sha, baseline_sha)
    right, right_outcomes = evaluate(gold, candidate, plan_sha, candidate_sha)
    for ident in set(baseline) & set(candidate):
        a, b = baseline[ident], candidate[ident]
        if a["status"] == b["status"] == "ok" and (
            not a.get("input_sha256") or a["input_sha256"] != b.get("input_sha256")
        ):
            raise ValueError("Paired native input differs between arms")
    return {"rows": len(gold), "baseline": left, "candidate": right,
            "exact_match_delta": right["exact_match"] - left["exact_match"],
            "macro_f1_delta": right["macro_f1"] - left["macro_f1"],
            "candidate_only_correct": sum(right_outcomes[k] and not left_outcomes[k] for k in gold),
            "baseline_only_correct": sum(left_outcomes[k] and not right_outcomes[k] for k in gold)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    for name in ("blind-inputs", "gold", "predictions"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-sha256", required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    planned = indexed(pinned(under(project, args.blind_inputs), args.blind_inputs_sha256), "id")
    if any([message["role"] for message in row["messages"]] != ["user"] for row in planned.values()):
        raise ValueError("Expected answer-free blind inputs")
    gold = {key: text(row["answer"]) for key, row in
            indexed(pinned(under(project, args.gold), args.gold_sha256), "id").items()}
    if set(gold) != set(planned):
        raise ValueError("Gold must cover exactly the frozen blind IDs")
    predictions = json.loads(pinned(under(project, args.predictions), args.predictions_sha256).read_bytes())
    if predictions["plan_sha256"] != args.blind_inputs_sha256 or set(predictions["arms"]) != {"baseline", "candidate"}:
        raise ValueError("Prediction manifest is outside the requested paired blind scope")
    rows, checkpoints = {}, {}
    for arm, record in predictions["arms"].items():
        ref = record["prediction"]
        rows[arm] = indexed(pinned(under(project, ref["path"]), ref["sha256"]), "question_id")
        checkpoints[arm] = record["checkpoint_sha256"]
    print(json.dumps(score(gold, rows["baseline"], rows["candidate"], args.blind_inputs_sha256,
                           checkpoints["baseline"], checkpoints["candidate"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
