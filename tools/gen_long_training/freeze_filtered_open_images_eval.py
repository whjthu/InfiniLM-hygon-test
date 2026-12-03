"""Derive a frozen answer-free evaluation subset after a training-overlap audit."""

from argparse import ArgumentParser
import json
from pathlib import Path

from dataset import file_hash, write_rows
from open_images_minicpm_ingestion import lines, pinned, write


def freeze(source, expect, overlap, output, task):
    doc = json.loads(pinned(source / "receipt.json", expect["source_receipt_sha256"]).read_bytes())
    if doc["formal_training_authorized"] is not False:
        raise ValueError("Expected the published research release")
    src = {name: pinned(source / name, digest) for name, digest in expect["files"].items()}
    audit = json.loads(pinned(overlap, expect["overlap_receipt_sha256"]).read_bytes())["audit"]
    groups_to_remove = set(audit["open_images_holdout_groups_with_coco_collision"]["test"])
    previous = lines(src["test.jsonl"])
    evidence = {row["id"]: row for row in lines(src["questions-evidence.jsonl"]) if row["split"] == "test"}
    labels = {row["id"]: row for row in lines(src["gold.private.jsonl"])}
    ids = {row["id"] for row in previous}
    if len(ids) != len(previous) or evidence.keys() != ids or labels.keys() != ids:
        raise ValueError("Input, evidence and private label IDs differ")
    by_task = [r for r in previous if evidence[r["id"]]["task"] == task]
    selected = [r for r in by_task if evidence[r["id"]]["group_id"] not in groups_to_remove]
    groups = {evidence[row["id"]]["group_id"] for row in selected}
    if not selected or groups & groups_to_remove or any([m["role"] for m in row["messages"]] != ["user"] for row in selected):
        raise ValueError("Filtered prompts should be nonempty, answer-free and independent of excluded groups")
    output.mkdir(mode=0o700)
    write_rows(output / "test.jsonl", selected)
    public_fields = ("id", "split", "group_id", "image_sha256", "task")
    write_rows(output / "questions-evidence.jsonl", [{key: evidence[r["id"]][key] for key in public_fields} for r in selected])
    private = output / "gold.private.jsonl"
    private.touch(mode=0o600, exist_ok=False)
    with private.open("w", encoding="utf-8", newline="\n") as stream:
        for row in selected:
            stream.write(json.dumps(labels[row["id"]], ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
    receipt = dict(schema=1, formal_training_authorized=False, evaluation_only=True, task=task,
                   source_receipt_sha256=expect["source_receipt_sha256"],
                   overlap_receipt_sha256=expect["overlap_receipt_sha256"], groups=len(groups), questions=len(selected),
                   questions_before_exclusions=len(by_task), excluded_questions=len(by_task) - len(selected),
                   excluded_groups=len({evidence[row["id"]]["group_id"] for row in by_task} & groups_to_remove),
                   files={name: file_hash(output / name) for name in src},
                   original_prediction_reuse="Require identical unmodified question and media SHA, exact model/checkpoint, template, decoder and scoring version, and unique matching IDs. Keep missing predictions in the denominator.")
    write(output / "receipt.json", receipt)
    return receipt


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "claim", "overlap", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--claim-sha256", required=True)
    args = parser.parse_args()
    cfg = json.loads(pinned(args.claim, args.claim_sha256).read_bytes())
    print(json.dumps(freeze(args.source, cfg, args.overlap, args.output, cfg["task"]), allow_nan=False))


if __name__ == "__main__":
    main()
