"""Combine independently frozen COCO tasks without crossing image splits."""

import argparse
import json
from pathlib import Path

import dataset


def build(project, spec, output):
    splits = {s: [] for s in dataset.SPLITS}
    by_image, answer_rows, identities, task_rows = {}, [], set(), {}
    if len(spec["sources"]) < 2:
        raise ValueError("A joint release needs multiple distinct question tasks")
    for task, source in spec["sources"].items():
        root = dataset.inside(project, source["run"])
        receipt_path = dataset.pinned(root, "dataset/receipt.json", source["sha256"])
        receipt = json.loads(receipt_path.read_bytes())
        if receipt["model"] != "minicpm" or receipt["manifest_sha256"] != spec["image_manifest_sha256"]:
            raise ValueError("Question tasks do not derive from one image roster")
        gold_path = dataset.pinned(root, "dataset/blind-labels.jsonl", receipt["blind_gold_sha256"])
        gold = {row["id"]: row for row in dataset.read_manifest(gold_path)}
        task_rows[task] = receipt["rows"]
        for split in splits:
            path = dataset.pinned(root, receipt["outputs"][split], receipt["output_sha256"][split])
            rows = dataset.read_manifest(path)
            if len(rows) != receipt["rows"][split]:
                raise ValueError("Source split count changed")
            for row in rows:
                image, = row["images"]
                media = Path(image).resolve(strict=True)
                if not media.is_relative_to(project) or by_image.setdefault(str(media), split) != split:
                    raise ValueError("The same source image appears across splits")
                roles = [message["role"] for message in row["messages"]]
                if split == "test":
                    if roles != ["user"] or row["id"] not in gold:
                        raise ValueError("Test data must be answer-free and independently scored")
                    entry = gold.pop(row["id"])
                    row["id"] = f"{task}:{row['id']}"
                    answer_rows.append(dict(entry, id=row["id"], task=task))
                elif roles != ["user", "assistant"]:
                    raise ValueError("Expected labeled question-answer inputs")
                key = (str(media), row["messages"][0]["content"])
                if key in identities:
                    raise ValueError("Repeated image and question")
                identities.add(key)
                splits[split].append(row)
        if gold:
            raise ValueError("Unused blind labels remain")
    target = output / "dataset"
    target.mkdir(parents=True)
    outputs, pins = {}, {}
    for split, rows in splits.items():
        path = target / f"{split}.jsonl"
        dataset.write_rows(path, rows)
        outputs[split] = path.relative_to(output).as_posix()
        pins[split] = dataset.file_hash(path)
    private = target / "blind-labels.jsonl"
    dataset.write_rows(private, answer_rows)
    receipt = dict(schema=1, model="minicpm", dataset_name="COCO 六项图像理解任务联合训练",
                   manifest_sha256=spec["image_manifest_sha256"], sources=spec["sources"], task_rows=task_rows,
                   rows={s: len(rows) for s, rows in splits.items()},
                   groups={s: sum(split == s for split in by_image.values()) for s in splits},
                   outputs=outputs, output_sha256=pins, blind_gold_sha256=dataset.file_hash(private))
    path = target / "receipt.json"
    dataset.write(path, receipt)
    return dict(receipt=receipt, sha256=dataset.file_hash(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    if not args.output.resolve().is_relative_to(project):
        raise ValueError("Output must remain on the shared project")
    print(json.dumps(build(project, json.loads(args.spec.read_bytes()), args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
