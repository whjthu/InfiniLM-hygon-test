"""Convert a frozen GBIF media inventory to MiniCPM species classification inputs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

import dataset


NAME = "GBIF closed-set species identification"
BINOMIAL = re.compile(r"^[A-Z][a-z]+ [a-z]+(?=\s|$)")


def prepare(root, run, receipt_sha256, minimum_train, minimum_heldout):
    receipt_path = root / "receipt.json"
    if dataset.file_hash(receipt_path) != receipt_sha256:
        raise ValueError("GBIF release receipt differs from the frozen input")
    receipt = json.loads(receipt_path.read_bytes())
    asset_root = Path(receipt["asset_root"]).resolve(strict=True)
    if not asset_root.is_relative_to(root.parents[1]):
        raise ValueError("GBIF media root is outside the shared datasets directory")
    groups, images, eligible, excluded, inputs = {}, {}, {}, Counter(), {}
    for split, filename in (("train", "train.jsonl"), ("dev", "dev.jsonl"), ("test", "blind.jsonl")):
        manifest = root / filename
        inputs[split] = dataset.file_hash(manifest)
        pin = receipt["splits"]["blind" if split == "test" else split]
        if pin["manifest"] != filename or pin["sha256"] != inputs[split]:
            raise ValueError("GBIF split does not match its published hash")
        selected = []
        for row in dataset.read_manifest(manifest):
            group, pin = row["group_id"], row["sha256"]
            if groups.setdefault(group, split) != split or pin in images:
                raise ValueError("The GBIF inventory repeats image bytes or leaks groups across splits")
            images[pin] = split
            labels = set()
            for source in row["sources"]:
                if source["provider"] != "gbif" or source["license"]["code"] not in {"by", "cc0"}:
                    continue
                if match := BINOMIAL.match(source.get("scientific_name_source") or ""):
                    labels.add(match[0])
            if len(labels) != 1:
                excluded["missing_or_conflicting_taxonomy"] += 1
                continue
            selected.append((row, labels.pop()))
        eligible[split] = selected
    counts = {}
    for split, rows in eligible.items():
        coverage = defaultdict(set)
        for row, label in rows:
            coverage[label].add(row["group_id"])
        counts[split] = {label: len(items) for label, items in coverage.items()}
    taxonomy = sorted(label for label, count in counts["train"].items() if count >= minimum_train
                      and all(counts[s].get(label, 0) >= minimum_heldout for s in ("dev", "test")))
    if len(taxonomy) < 4:
        raise ValueError("At least four species must have independent train, dev and blind groups")
    allowed = set(taxonomy)
    prompt = "Which species is shown? Choose one scientific name: " + "; ".join(taxonomy) + ". Reply with the name only."
    out = run / "dataset"
    out.mkdir(parents=True, exist_ok=False)
    outputs, pins, rows_by_split, groups_by_split = {}, {}, {}, {}
    blind_gold = []
    for split, entries in eligible.items():
        records, roster = [], set()
        for row, label in entries:
            if label not in allowed:
                excluded["class_without_split_coverage"] += 1
                continue
            path = dataset.pinned(asset_root, row["image"], row["sha256"])
            roster.add(row["group_id"])
            question = dict(role="user", content="<image>\n" + prompt)
            sample = dict(images=[str(path)], messages=[question])
            if split == "test":
                sample["id"] = row["sha256"]
                blind_gold.append(dict(id=row["sha256"], group=row["group_id"], species=label))
            else:
                sample["messages"].append(dict(role="assistant", content=label))
            records.append(sample)
        path = out / f"{split}.jsonl"
        dataset.write_rows(path, records)
        outputs[split] = path.relative_to(run).as_posix()
        pins[split] = dataset.file_hash(path)
        rows_by_split[split] = len(records)
        groups_by_split[split] = len(roster)
    gold = out / "blind-labels.jsonl"
    dataset.write_rows(gold, blind_gold)
    result = dict(model="minicpm", dataset_name=NAME, rows=rows_by_split, groups=groups_by_split,
                  outputs=outputs, output_sha256=pins, manifest_sha256=sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
                  release_receipt_sha256=receipt_sha256, input_sha256=inputs, label_source="GBIF occurrence scientific name",
                  taxonomy=taxonomy, class_groups={s: {c: n for c, n in t.items() if c in allowed} for s, t in counts.items()},
                  blind_gold_sha256=dataset.file_hash(gold), excluded=dict(excluded))
    dataset.write(out / "receipt.json", result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--minimum-train-groups", type=int, default=10)
    parser.add_argument("--minimum-heldout-groups", type=int, default=3)
    a = parser.parse_args()
    if min(a.minimum_train_groups, a.minimum_heldout_groups) < 1:
        parser.error("Independent group minimums must be positive")
    print(json.dumps(prepare(a.root.resolve(strict=True), a.run.resolve(), a.receipt_sha256,
                             a.minimum_train_groups, a.minimum_heldout_groups), ensure_ascii=False))


if __name__ == "__main__":
    main()
