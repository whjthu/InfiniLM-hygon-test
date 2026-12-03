"""Prepare MiniCPM region-depth training and score predictions by original pair."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import dataset


VERSION = "tum-native-region-depth-order-v1"
NAME = "TUM region depth order"


def boxes_inside(boxes, width, height):
    if len(boxes) != 2:
        raise ValueError("A depth question needs two boxes")
    for x1, y1, x2, y2 in boxes:
        if any(type(v) is not int for v in (x1, y1, x2, y2)) or not (
                0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("Region outside the original RGB frame")
    a, b = boxes
    if min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]):
        raise ValueError("The compared regions overlap")


def direction(row):
    a, b = row["median_depth_m"]
    nearer = row["nearer_region"]
    if (type(nearer) is not int or not all(math.isfinite(v) and v > 0 for v in (a, b))
            or abs(a - b) < 0.30 - 1e-8 or nearer != int(b < a)):
        raise ValueError("The depth separation and nearer label do not agree")
    return nearer


def viewed(row, image, shape, swapped, label):
    boxes = list(row["regions_xyxy"])
    if swapped:
        boxes.reverse()
    a, b = ("[" + ", ".join(map(str, box)) + "]" for box in boxes)
    width, height = shape
    content = (f"<image>\nIn this {width} by {height} image, which region is physically nearer to the camera? "
               f"The rectangles use pixel [left, top, right, bottom]. A: {a}. B: {b}. Reply only A or B.")
    sample = dict(id=row["id"] + ("-ba" if swapped else "-ab"), images=[str(image)],
                  messages=[dict(role="user", content=content)])
    if label is not None:
        sample["messages"].append(dict(role="assistant", content="AB"[label ^ swapped]))
    return sample


def prepare(project, run, release_sha, variant):
    release = project / "datasets/multimodal-releases" / VERSION
    receipt = json.loads(dataset.pinned(release, "receipt.json", release_sha).read_bytes())
    if receipt["version_id"] != VERSION:
        raise ValueError("Unexpected region-depth release")

    paths, pins = {}, {}
    for name in ("assets.private.jsonl", *(split + ".jsonl" for split in dataset.SPLITS)):
        pin = receipt["outputs"][name]
        path = dataset.pinned(release, name, pin["sha256"])
        if path != Path(pin["path"]).resolve(strict=True) or path.stat().st_size != pin["bytes"]:
            raise ValueError(f"Bad pinned manifest identity: {name}")
        paths[name], pins[name] = path, pin["sha256"]
    assets = {}
    for asset in dataset.read_manifest(paths["assets.private.jsonl"]):
        if asset["id"] in assets:
            raise ValueError("Duplicate original asset ID")
        assets[asset["id"]] = asset

    group_splits, image_splits, frame_splits, checked_images = {}, {}, {}, {}
    receipts, rendered, groups, counts, labels, pair_ids = {}, {}, {}, {}, {}, set()
    for split in dataset.SPLITS:
        rendered[split], receipts[split], groups[split], labels[split] = [], [], set(), Counter()
        rows = dataset.read_manifest(paths[split + ".jsonl"])
        for row in rows:
            ident = row["id"]
            asset = assets.pop(ident)
            if row["task"] != "which_region_is_nearer" or asset["split"] != split or ident in pair_ids:
                raise ValueError("Question and asset disagree on identity, task or split")
            pair_ids.add(ident)
            group, frame, image_pin = asset["group"], asset["parent_frame"], asset["rgb_sha256"]
            if (group_splits.setdefault(group, split) != split
                    or frame_splits.setdefault(frame, split) != split
                    or image_splits.setdefault(image_pin, split) != split):
                raise ValueError("Recording, original frame or RGB bytes cross partitions")
            groups[split].add(group)
            image, = row["images"]
            path = Path(image).resolve(strict=True)
            if not path.is_relative_to(project / "datasets"):
                raise ValueError("Expected RGB beneath the shared datasets tree")
            cached = checked_images.get(path)
            if cached is None:
                pinned = dataset.pinned(project, path.relative_to(project).as_posix(), image_pin)
                cached = image_pin, dataset.image_shape(pinned)
                checked_images[path] = cached
            if cached[0] != image_pin:
                raise ValueError("Same RGB path has conflicting source pins")
            shape = cached[1]
            boxes_inside(row["regions_xyxy"], *shape)
            if split == "test" and {"nearer_region", "median_depth_m"} & row.keys():
                raise ValueError("Blind RGB manifest contains answer columns")
            answer = None if split == "test" else direction(row)
            if answer is not None:
                labels[split]["AB"[answer]] += 1
            receipts[split].append(dict(id=ident, group=group, parent_frame=frame, rgb_sha256=image_pin))
            use_swap = variant == "paired" or split != "train"
            for swapped in (False, True) if use_swap else (False,):
                rendered[split].append(viewed(row, path, shape, swapped, answer))
        counts[split] = len(rows)
        if receipt["counts"][split] != dict(rows=len(rows), groups=len(groups[split])):
            raise ValueError("Published row or recording denominator changed")
    if assets:
        raise ValueError("Original asset manifest has orphaned rows")

    if run.exists():
        raise FileExistsError(f"Refusing to rewrite dataset attempt {run}")
    with TemporaryDirectory(prefix=".region-depth-", dir=run.parent) as temporary:
        stage = Path(temporary) / run.name
        out = stage / "dataset"
        out.mkdir(parents=True)
        outputs, output_pins = {}, {}
        for split in dataset.SPLITS:
            view, pairs = out / (split + ".jsonl"), out / (split + "-pairs.jsonl")
            dataset.write_rows(view, rendered[split])
            dataset.write_rows(pairs, receipts[split])
            outputs[split] = view.relative_to(stage).as_posix()
            output_pins[split] = dataset.file_hash(view)
            output_pins[split + "_pairs"] = dataset.file_hash(pairs)
        result = dict(model="minicpm", dataset_name=NAME, release_receipt_sha256=release_sha,
                      manifest_sha256=sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest(),
                      source_manifests=pins, outputs=outputs, output_sha256=output_pins,
                      original_questions=counts, rows={s: len(v) for s, v in rendered.items()},
                      groups={s: len(v) for s, v in groups.items()}, variant=variant,
                      checked_rgb_images=len(checked_images), canonical_answer_histograms=labels,
                      blind_gold_reads=0, release_formal_training_authorized=receipt["formal_training_authorized"])
        dataset.write(out / "receipt.json", result)
        stage.rename(run)
    return result


def paired_scores(reference, predictions):
    """Count invalid and missing predictions as incorrect over the frozen pair denominator."""
    expected = {row["id"]: direction(row) for row in reference}
    if len(expected) != len(reference):
        raise ValueError("Duplicate reference pairs")
    seen = {}
    for entry in predictions:
        ident, value = entry["id"], entry["prediction"]
        pair, suffix = ident.rsplit("-", 1)
        if pair not in expected or suffix not in {"ab", "ba"} or ident in seen:
            raise ValueError("Unexpected or duplicate prediction")
        seen[ident] = value.strip().upper() if isinstance(value, str) else None
    result = Counter(canonical_correct=0, swapped_correct=0, both_correct=0,
                     consistent_pairs=0, missing_outputs=0, invalid_outputs=0)
    for ident, label in expected.items():
        ids = [ident + suffix for suffix in ("-ab", "-ba")]
        a, b = (seen.get(item) for item in ids)
        canonical, swapped = a == "AB"[label], b == "AB"[label ^ 1]
        result["canonical_correct"] += canonical
        result["swapped_correct"] += swapped
        result["both_correct"] += canonical and swapped
        result["consistent_pairs"] += a in {"A", "B"} and b in {"A", "B"} and a != b
        result["missing_outputs"] += sum(item not in seen for item in ids)
        result["invalid_outputs"] += sum(item in seen and seen[item] not in {"A", "B"} for item in ids)
    return dict(original_pairs=len(expected), **result)


def main():
    parser = ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    prepare_cli = subparsers.add_parser("prepare")
    prepare_cli.add_argument("project", type=Path)
    prepare_cli.add_argument("run", type=Path)
    prepare_cli.add_argument("--receipt-sha256", required=True)
    prepare_cli.add_argument("--variant", choices=("canonical", "paired"), required=True)
    score_cli = subparsers.add_parser("score")
    score_cli.add_argument("reference", type=Path)
    score_cli.add_argument("predictions", type=Path)
    score_cli.add_argument("--reference-sha256", required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        report = prepare(args.project.resolve(strict=True), args.run.resolve(), args.receipt_sha256, args.variant)
    else:
        reference = dataset.pinned(args.reference.parent.resolve(), args.reference.name, args.reference_sha256)
        report = paired_scores(dataset.read_manifest(reference), dataset.read_manifest(args.predictions))
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
