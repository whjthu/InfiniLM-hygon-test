"""Derive spatial LoRA prompts from COCO boxes in the actual SDXL crop."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import math
import os
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile


CAPTION_DIRECTION = re.compile(r"\b(left|right|top|bottom|upper|lower|above|below|under|over|beneath)\b", re.I)
PHOTO_COUNTS = {"train": 4000, "dev": 256, "test": 256}
RESOLUTION = 512


def crop(width, height):
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError("Invalid COCO image dimensions")
    side = RESOLUTION
    resized = (side, height * side // width) if width < height else (width * side // height, side)
    rw, rh = resized
    return (rw / width, rh / height, round((rw - side) / 2), round((rh - side) / 2))


def project(box, transform):
    x, y, w, h = map(float, box)
    if not all(map(math.isfinite, (x, y, w, h))) or w <= 0 or h <= 0:
        return None
    sx, sy, l, t = transform
    side = RESOLUTION
    x0, x1 = max(0., (sx*x-l)/side), min(1., (sx*(x+w)-l)/side)
    y0, y1 = max(0., (sy*y-t)/side), min(1., (sy*(y+h)-t)/side)
    if x1 <= x0 or y1 <= y0:
        return None
    area = (x1-x0)*(y1-y0)
    visible = area / (w*h*sx*sy/side**2)
    return (x0, y0, x1, y1), area, visible


def position(boxes, width, height):
    transform = crop(width, height)
    category_counts = Counter(box["category_id"] for box in boxes)
    candidates = []
    for box in boxes:
        if box["iscrowd"] or category_counts[box["category_id"]] != 1:
            continue
        shown = project(box["bbox"], transform)
        if shown is not None and shown[1] >= .012 and shown[2] >= .85:
            candidates.append((box, shown[0]))
    choices = []
    for (a, (x0,y0,x1,y1)), (b, (X0,Y0,X1,Y1)) in combinations(candidates, 2):
        dx, dy = (x0+x1-X0-X1)/2, (y0+y1-Y0-Y1)/2
        gx, gy = max(X0-x1, x0-X1), max(Y0-y1, y0-Y1)
        if gx >= .025 and abs(dx) >= max(.20, 1.5*abs(dy)):
            axis, gap, first, second = ("horizontal", gx, a, b) if dx < 0 else ("horizontal", gx, b, a)
        elif gy >= .025 and abs(dy) >= max(.20, 1.5*abs(dx)):
            axis, gap, first, second = ("vertical", gy, a, b) if dy < 0 else ("vertical", gy, b, a)
        else:
            continue
        choices.append((gap, int(first["id"]), int(second["id"]), axis, first, second))
    if not choices:
        return None
    return max(choices, key=lambda row: row[:3])[3:]


def prompt(left, right, axis):
    relation = "to the left of" if axis == "horizontal" else "above"
    left_article = "an" if left[0].lower() in "aeiou" else "a"
    right_article = "an" if right[0].lower() in "aeiou" else "a"
    return f"In the photo, {left_article} {left} is {relation} {right_article} {right}."


def pin(path):
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


def pinned(path, expected):
    if not re.fullmatch(r"[0-9a-f]{64}", expected) or pin(path) != expected:
        raise ValueError(f"Input SHA changed for {path.name}")


def derive(manifest, manifest_sha, annotations, annotations_sha, min_changed, min_per_axis, output=None):
    pinned(manifest, manifest_sha)
    pinned(annotations, annotations_sha)
    photos = [json.loads(line) for line in manifest.read_bytes().splitlines() if line.strip()]
    splits = Counter(row["split"] for row in photos)
    ids = {row["official_image_id"] for row in photos}
    if splits != PHOTO_COUNTS or len(ids) != len(photos) or len({row["sha256"] for row in photos}) != len(photos):
        raise ValueError("The exact COCO4000 pilot photo roster changed")
    if any(row["license"] != "CC-BY-2.0" or not row["attribution"]["photo_page"] for row in photos):
        raise ValueError("Original pilot photo provenance is incomplete")
    train_ids = {row["official_image_id"] for row in photos if row["split"] == "train"}
    boxes = defaultdict(list)
    with ZipFile(annotations) as archive:
        source = json.loads(archive.read("annotations/instances_train2017.json"))
        names = {row["id"]: row["name"] for row in source["categories"]}
        dims = {row["id"]: (row["width"], row["height"]) for row in source["images"] if row["id"] in train_ids}
        for row in source["annotations"]:
            if row["image_id"] in dims:
                boxes[row["image_id"]].append(row)
    if set(dims) != train_ids:
        raise ValueError("Original train photos do not map exactly to COCO instances")
    changed, pairs = Counter(), set()
    for photo in photos:
        if photo["split"] != "train" or CAPTION_DIRECTION.search(photo["caption"]):
            continue
        ident = photo["official_image_id"]
        relation = position(boxes[ident], *dims[ident])
        if relation:
            axis, first, second = relation
            labels = names[first["category_id"]], names[second["category_id"]]
            pairs.add(tuple(sorted(labels)))
            changed[axis] += 1
            photo["caption"] = prompt(*labels, axis) + " " + photo["caption"].strip()
            photo["spatial_annotation"] = {"axis": axis, "left_or_upper_id": first["id"], "right_or_lower_id": second["id"]}
    if sum(changed.values()) < min_changed or any(changed[axis] < min_per_axis for axis in ("vertical", "horizontal")):
        raise ValueError(f"Insufficient unambiguous captions in the admitted cohort: {dict(changed)}")
    lines = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in photos).encode()
    result = {"counts": dict(splits), "input_manifest_sha256": manifest_sha, "annotation_zip_sha256": annotations_sha,
              "derived_manifest_sha256": sha256(lines).hexdigest(), "rewritten_train_by_axis": dict(changed),
              "unique_unordered_training_category_pairs": len(pairs), "resolution": RESOLUTION,
              "changed_splits": ["train"], "photo_bytes_changed": False}
    if output:
        with TemporaryDirectory(dir=output.parent, prefix=".spatial-") as folder:
            pending = Path(folder) / "manifest.jsonl"
            with pending.open("xb") as stream:
                stream.write(lines)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(pending, output)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--manifest-sha", required=True)
    parser.add_argument("--annotations-sha", required=True)
    parser.add_argument("--min-changed", type=int, default=200)
    parser.add_argument("--min-per-axis", type=int, default=60)
    parser.add_argument("--output", type=Path, help="Omit for a read-only manifest SHA preview.")
    args = parser.parse_args()
    if args.min_changed < 1 or args.min_per_axis < 1:
        parser.error("Minimum relation counts must be positive")
    result = derive(args.manifest, args.manifest_sha, args.annotations, args.annotations_sha,
                    args.min_changed, args.min_per_axis, args.output)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
