"""Add verified visible-instance counts to a frozen COCO photo pilot."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from coco_spatial_caption import PHOTO_COUNTS, RESOLUTION, crop, pinned, project


COUNT_WORDS = {2: "two", 3: "three", 4: "four"}
PLURALS = {
    "person": "people", "sheep": "sheep", "mouse": "mice", "knife": "knives",
    "skis": "pairs of skis", "scissors": "pairs of scissors", "sports ball": "sports balls",
}
NUMBERED = re.compile(r"\b(?:[0-9]+|one|two|three|four|five|six|seven|eight|nine|ten|pair|several)\b", re.I)


def plural(name):
    if name in PLURALS:
        return PLURALS[name]
    if name.endswith("y") and name[-2] not in "aeiou":
        return name[:-1] + "ies"
    return name + ("es" if name.endswith(("s", "x", "ch", "sh")) else "s")


def intersection_over_union(a, b):
    x0, y0, x1, y1 = a
    X0, Y0, X1, Y1 = b
    intersection = max(0, min(x1, X1) - max(x0, X0)) * max(0, min(y1, Y1) - max(y0, Y0))
    return intersection / ((x1 - x0)*(y1 - y0) + (X1 - X0)*(Y1 - Y0) - intersection)


def clear_count(raw, width, height):
    by_category = defaultdict(list)
    transform = crop(width, height)
    for annotation in raw:
        by_category[annotation["category_id"]].append(annotation)
    options = []
    for category, annotations in by_category.items():
        if len(annotations) not in COUNT_WORDS or any(row["iscrowd"] for row in annotations):
            continue
        boxes = [project(row["bbox"], transform) for row in annotations]
        if any(v is None or v[1] < .004 or v[2] < .85 for v in boxes):
            continue
        if any(intersection_over_union(a[0], b[0]) > .45 for a, b in combinations(boxes, 2)):
            continue
        options.append((min(v[1] for v in boxes), len(boxes), category, sorted(row["id"] for row in annotations)))
    return max(options) if options else None


def derive(manifest, manifest_sha, annotations, annotations_sha, minimum_changed, output=None, *,
           author_sidecar=None, author_receipt_sha=None):
    pinned(manifest, manifest_sha)
    pinned(annotations, annotations_sha)
    photos = [json.loads(line) for line in manifest.read_bytes().splitlines() if line.strip()]
    split_counts = Counter(row["split"] for row in photos)
    expected_counts = PHOTO_COUNTS
    if author_sidecar is not None:
        from coco_original_author_index import COCO_PINS, COUNTS, require_complete_author_sidecar

        if manifest_sha != COCO_PINS["manifest.jsonl"] or not author_receipt_sha:
            raise ValueError("Select the exact frozen COCO6000 input and its complete author receipt")
        require_complete_author_sidecar(author_sidecar, author_receipt_sha, photos)
        expected_counts = COUNTS
    elif author_receipt_sha is not None:
        raise ValueError("The author receipt requires its original sidecar directory")
    if (split_counts != expected_counts or len({row["official_image_id"] for row in photos}) != len(photos)
            or len({row["sha256"] for row in photos}) != len(photos)
            or any(row["license"] != "CC-BY-2.0" or not row["attribution"]["photo_page"] for row in photos)):
        raise ValueError("The frozen COCO photo roster differs")
    train_ids = {row["official_image_id"] for row in photos if row["split"] == "train"}
    by_image = defaultdict(list)
    with ZipFile(annotations) as archive:
        original = json.loads(archive.read("annotations/instances_train2017.json"))
        dimensions = {row["id"]: (row["width"], row["height"]) for row in original["images"]
                      if row["id"] in train_ids}
        taxonomy = {row["id"]: row["name"] for row in original["categories"]}
        for row in original["annotations"]:
            if row["image_id"] in train_ids:
                by_image[row["image_id"]].append(row)
    if dimensions.keys() != train_ids:
        raise ValueError("Frozen training photo roster does not match official instances")
    changed, categories = Counter(), Counter()
    for sample in photos:
        ident = sample["official_image_id"]
        if sample["split"] != "train":
            continue
        choice = clear_count(by_image[ident], *dimensions[ident])
        if choice is None:
            continue
        _, count, category, members = choice
        name = taxonomy[category]
        if name in {"skis", "scissors"}:
            # The COCO annotation unit for these classes does not assert that two blades or skis form a pair.
            continue
        if NUMBERED.search(sample["caption"]) and re.search(
                rf"\b(?:{re.escape(name)}|{re.escape(plural(name))})\b", sample["caption"], re.I):
            # Original captions may describe objects outside the actual SDXL crop.
            continue
        sample["caption"] = f"The photo shows {COUNT_WORDS[count]} visible {plural(name)}. " + sample["caption"].strip()
        sample["count_annotation"] = {"class": name, "count": count, "instances": members}
        changed[count] += 1
        categories[name] += 1
    if sum(changed.values()) < minimum_changed or len(changed) < 2:
        raise ValueError(f"Too few clear instance counts: {dict(changed)}")
    payload = "".join(json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n" for x in photos).encode()
    if output:
        with TemporaryDirectory(dir=output.parent, prefix=".coco-count-") as folder:
            staged = Path(folder) / "manifest.jsonl"
            with staged.open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(staged, output)
    return {"schema": 1, "source_manifest_sha256": manifest_sha, "annotation_zip_sha256": annotations_sha,
            "derived_manifest_sha256": sha256(payload).hexdigest(), "resolution": RESOLUTION,
            "counts": dict(split_counts), "rewritten_train": sum(changed.values()),
            "rewritten_by_count": dict(changed), "distinct_categories": len(categories),
            "photo_bytes_changed": False, "heldout_rows_unchanged": True,
            **({"author_receipt_sha256": author_receipt_sha} if author_sidecar is not None else {})}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--manifest-sha", required=True)
    parser.add_argument("--annotations-sha", required=True)
    parser.add_argument("--min-changed", type=int, default=200)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--author-sidecar", type=Path)
    parser.add_argument("--author-receipt-sha")
    args = parser.parse_args()
    if args.min_changed < 1:
        parser.error("Expected positive count coverage")
    result = derive(args.manifest, args.manifest_sha, args.annotations, args.annotations_sha,
                    args.min_changed, args.output, author_sidecar=args.author_sidecar,
                    author_receipt_sha=args.author_receipt_sha)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
