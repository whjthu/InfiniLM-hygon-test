"""Build successor MiniCPM datasets from published, checksum-bound shared data."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import dataset


def prepare(source, target, expected, task, group_inventory=None):
    receipt_path = source / ("receipt.json" if task == "caption" else "dataset/receipt.json")
    if dataset.file_hash(receipt_path) != expected:
        raise ValueError("Published input receipt changed")
    receipt = json.loads(receipt_path.read_bytes())
    gold = None
    if task == "caption":
        label = "COCO grounded scene captioning"
        manifest = dataset.pinned(source, "manifest.jsonl", receipt["outputs"]["manifest.jsonl"]["sha256"])
        rows = {split: [] for split in dataset.SPLITS}
        groups, hashes, ids = {}, {}, set()
        gold = []
        for row in dataset.read_manifest(manifest):
            split, group, pin, ident = (row[k] for k in ("split", "group", "sha256", "id"))
            if (ident in ids or group in groups or pin in hashes or split not in rows
                    or row["license"] != "CC-BY-2.0" or not row["attribution"]["photo_page"]):
                raise ValueError("Duplicate image, label or unavailable rights information")
            ids.add(ident)
            groups[group] = split
            hashes[pin] = split
            image = dataset.pinned(source, row["file"], pin)
            if not isinstance(row["caption"], str) or not row["caption"].strip():
                raise ValueError("Empty official caption")
            question = dict(role="user", content="<image>\nDescribe the visible scene in one sentence. Include objects and their spatial relationships when visible.")
            sample = dict(images=[str(image)], messages=[question])
            if split == "test":
                sample["id"] = ident
                gold.append(dict(id=ident, caption=row["caption"], image_sha256=pin))
            else:
                sample["messages"].append(dict(role="assistant", content=row["caption"]))
            rows[split].append(sample)
        group_counts = {split: len(samples) for split, samples in rows.items()}
        if group_counts != {s: receipt["counts"][s]["groups"] for s in dataset.SPLITS}:
            raise ValueError("Converted caption split counts differ from the release")
    else:
        label = "GBIF eight species class-balanced identification"
        if receipt["dataset_name"] != "GBIF closed-set species identification" or len(receipt["taxonomy"]) != 8:
            raise ValueError("Expected the original eight-species training data")
        manifests = {s: dataset.pinned(source, receipt["outputs"][s], receipt["output_sha256"][s]) for s in dataset.SPLITS}
        rows = {s: dataset.read_manifest(p) for s, p in manifests.items()}
        by_species = defaultdict(list)
        for row in rows["train"]:
            by_species[row["messages"][-1]["content"]].append(row)
        if set(by_species) != set(receipt["taxonomy"]) or any(len(x) < 10 for x in by_species.values()):
            raise ValueError("Original taxonomy cannot support this comparison")
        for items in by_species.values():
            items.sort(key=lambda row: sha256(row["images"][0].encode()).hexdigest())
        rows["train"] = [by_species[c][slot % len(by_species[c])] for slot in range(64) for c in sorted(by_species)]
        selected = {row["images"][0] for row in rows["train"]}
        if group_inventory is None or dataset.file_hash(group_inventory) != receipt["input_sha256"]["train"]:
            raise ValueError("Expected the frozen source image grouping")
        source_groups = {row["sha256"]: row["group_id"] for row in dataset.read_manifest(group_inventory)}
        group_counts = {**receipt["groups"], "train": len({source_groups[Path(p).stem] for p in selected})}
        if {r["images"][0] for s in ("dev", "test") for r in rows[s]} & selected:
            raise ValueError("Class balancing crossed the original holdouts")
    directory = target / "dataset"
    directory.mkdir(parents=True, exist_ok=False)
    paths = {s: directory / (s + ".jsonl") for s in dataset.SPLITS}
    for split, path in paths.items():
        dataset.write_rows(path, rows[split])
    result = dict(schema=1, model="minicpm", dataset_name=label, manifest_sha256=expected,
                  outputs={s: p.relative_to(target).as_posix() for s, p in paths.items()},
                  output_sha256={s: dataset.file_hash(p) for s, p in paths.items()},
                  rows={s: len(v) for s, v in rows.items()}, groups=group_counts)
    if task == "balanced_species":
        for split in ("dev", "test"):
            if result["output_sha256"][split] != receipt["output_sha256"][split]:
                raise ValueError("Class balancing modified a frozen evaluation split")
        result.update(train_unique_images=len(selected),
                      train_rows_per_species=64, taxonomy=receipt["taxonomy"], blind_gold_sha256=receipt["blind_gold_sha256"])
    if gold is not None:
        dataset.write_rows(directory / "blind-labels.jsonl", gold)
        result["blind_gold_sha256"] = dataset.file_hash(directory / "blind-labels.jsonl")
    dataset.write(directory / "receipt.json", result)
    return result


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("caption", "balanced_species"))
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("receipt_sha256")
    p.add_argument("--group-inventory", type=Path)
    a = p.parse_args()
    print(json.dumps(prepare(a.source.resolve(strict=True), a.target.resolve(), a.receipt_sha256, a.task,
                             a.group_inventory), ensure_ascii=False))


if __name__ == "__main__":
    main()
