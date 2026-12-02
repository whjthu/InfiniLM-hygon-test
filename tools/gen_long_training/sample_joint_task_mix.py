"""Make matched natural and task-balanced training samples from a frozen joint release."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import dataset


def select(by_task, seed):
    if len(by_task) < 2 or not all(by_task.values()):
        raise ValueError("The comparison requires at least two populated tasks")

    def order(row):
        return sha256(json.dumps([seed, row], ensure_ascii=False, sort_keys=True).encode()).digest()

    per_task = min(map(len, by_task.values()))
    tagged = {name: sorted(((name, row) for row in rows), key=order) for name, rows in by_task.items()}
    natural = sorted((row for rows in tagged.values() for row in rows), key=order)
    balanced = sorted((row for rows in tagged.values() for row in rows[:per_task]), key=order)
    return {"natural": natural[:len(balanced)], "balanced": balanced}


def build(project, run, expected, output, seed):
    receipt_path = dataset.pinned(run, "dataset/receipt.json", expected)
    joint = json.loads(receipt_path.read_bytes())
    by_task = {}
    for name, source in joint["sources"].items():
        root = dataset.inside(project, source["run"])
        original = json.loads(dataset.pinned(root, "dataset/receipt.json", source["sha256"]).read_bytes())
        path = dataset.pinned(root, original["outputs"]["train"], original["output_sha256"]["train"])
        by_task[name] = dataset.read_manifest(path)
        if len(by_task[name]) != joint["task_rows"][name]["train"]:
            raise ValueError("Source training row count differs")
    fixed = {s: dataset.pinned(run, joint["outputs"][s], joint["output_sha256"][s]) for s in ("dev", "test")}
    gold = dataset.pinned(run, "dataset/blind-labels.jsonl", joint["blind_gold_sha256"])
    groups = {row["images"][0] for path in fixed.values() for row in dataset.read_manifest(path)}
    output.mkdir()
    results = {}
    for arm, rows in select(by_task, seed).items():
        images = {row["images"][0] for _, row in rows}
        if groups.intersection(images):
            raise ValueError("A selected training image belongs to the frozen development or test split")
        base = output / arm / "dataset"
        base.mkdir(parents=True)
        dataset.write_rows(base / "train.jsonl", (row for _, row in rows))
        for name, path in fixed.items():
            (base / f"{name}.jsonl").write_bytes(path.read_bytes())
        (base / gold.name).write_bytes(gold.read_bytes())
        receipt = {**joint, "parent_joint_receipt_sha256": expected, "training_mixture": arm, "sampling_seed": seed,
                   "training_task_counts": dict(Counter(name for name, _ in rows)),
                   "rows": {**joint["rows"], "train": len(rows)},
                   "groups": {**joint["groups"], "train": len(images)},
                   "dataset_name": f"COCO joint question mix - {arm}",
                   "output_sha256": {**joint["output_sha256"], "train": dataset.file_hash(base / "train.jsonl")}}
        path = base / "receipt.json"
        dataset.write(path, receipt)
        results[arm] = {"dataset_sha256": dataset.file_hash(path), "rows": receipt["rows"],
                        "groups": receipt["groups"], "training_task_counts": receipt["training_task_counts"]}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("project", "run", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--joint-sha256", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    if not all(p.resolve().is_relative_to(project) for p in (args.run, args.output)):
        raise ValueError("Expected inputs and outputs in the shared project")
    print(json.dumps(build(project, args.run, args.joint_sha256, args.output, args.seed), allow_nan=False))


if __name__ == "__main__":
    main()
