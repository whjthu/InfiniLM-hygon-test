"""Prepare real COCO foreground masks for paired SDXL native/weighted pilot arms."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import pairwise
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from coco_spatial_caption import PHOTO_COUNTS, RESOLUTION, crop, pinned


PILOT_TRAIN_MINIMUM = 2000
PILOT_HOLDOUT_ROWS = 256


def clip_area(vertices, edges):
    shape = list(zip(vertices[::2], vertices[1::2]))
    for axis, bound, direction in ((0, edges[0], 1), (0, edges[2], -1), (1, edges[1], 1), (1, edges[3], -1)):
        if not shape:
            return 0.
        cropped = []
        for first, second in pairwise([*shape, shape[0]]):
            a = direction * (first[axis] - bound) >= 0
            b = direction * (second[axis] - bound) >= 0
            if a:
                cropped.append(first)
            if a != b:
                ratio = (bound - first[axis]) / (second[axis] - first[axis])
                cropped.append(tuple(first[i] + ratio * (second[i] - first[i]) for i in range(2)))
        shape = cropped
    return (abs(sum(a[0]*b[1] - a[1]*b[0] for a, b in pairwise([*shape, shape[0]]))) / 2
            if shape else 0.)


def build_release(source, manifest_sha, annotations, annotation_sha, output, admit=None):
    from PIL import Image, ImageDraw

    source = source.resolve(strict=True)
    output = output.resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Use a new release separate from source photos")
    pinned(source / "manifest.jsonl", manifest_sha)
    pinned(annotations, annotation_sha)
    original = [json.loads(line) for line in (source/"manifest.jsonl").read_bytes().splitlines() if line.strip()]
    if (Counter(row["split"] for row in original) != PHOTO_COUNTS
            or len({row["id"] for row in original}) != len(original)
            or len({row["sha256"] for row in original}) != len(original)
            or any(row["license"] != "CC-BY-2.0" or not row["attribution"]["photo_page"] for row in original)):
        raise ValueError("Expected the licensed frozen COCO4000 pilot")
    train_ids = {row["official_image_id"] for row in original if row["split"] == "train"}
    polygons = defaultdict(list)
    with ZipFile(annotations) as archive:
        data = json.loads(archive.read("annotations/instances_train2017.json"))
        sizes = {row["id"]: (row["width"], row["height"]) for row in data["images"] if row["id"] in train_ids}
        for instance in data["annotations"]:
            ident = instance["image_id"]
            if ident not in train_ids or instance["iscrowd"] or not isinstance(instance["segmentation"], list):
                continue
            for points in instance["segmentation"]:
                if isinstance(points, list) and len(points) >= 6 and len(points) % 2 == 0 and all(map(isfinite, points)):
                    polygons[ident].append(points)
    if sizes.keys() != train_ids:
        raise ValueError("Original photo IDs differ from COCO instances")
    manifest, rejected, excluded, mask_bytes = [], Counter(), [], 0

    def exclude(row, reason):
        rejected[reason] += 1
        excluded.append({"id": row["id"], "group": row["group"], "reason": reason, "split": row["split"]})

    with TemporaryDirectory(dir=output.parent, prefix=".sdxl-poly-mask-") as temp:
        stage = Path(temp) / "release"
        stage.mkdir()
        (stage/"masks").mkdir()
        for row in original:
            ident = row["official_image_id"]
            if row["split"] == "train":
                w, h = sizes[ident]
                sx, sy, left, top = crop(w, h)
                edges = left/sx, top/sy, (left+RESOLUTION)/sx, (top+RESOLUTION)/sy
                cutoff = .004 * RESOLUTION**2 / sx / sy
                foreground = [points for points in polygons[ident] if clip_area(points, edges) >= cutoff]
                if not foreground:
                    exclude(row, "no_clear_non_crowd_foreground")
                    continue
                mask = Image.new("L", (w, h))
                draw = ImageDraw.Draw(mask)
                for points in foreground:
                    draw.polygon(list(zip(points[::2], points[1::2])), fill=255)
                projected = mask.resize((round(w*sx), round(h*sy)), Image.Resampling.NEAREST)
                extrema = projected.crop((left, top, left+RESOLUTION, top+RESOLUTION)).getextrema()
                if extrema != (0, 255):
                    exclude(row, "empty_mask_in_actual_crop" if extrema[1] == 0 else "full_mask_in_actual_crop")
                    continue
                mask_path = stage/"masks"/f"{ident}.png"
                with mask_path.open("xb") as stream:
                    mask.save(stream, format="PNG", compress_level=3)
                raw = mask_path.read_bytes()
                row = dict(row, mask=mask_path.relative_to(stage).as_posix(), mask_sha256=sha256(raw).hexdigest())
                mask_bytes += len(raw)
            rel = Path(row["file"])
            photo = (source/rel).resolve(strict=True)
            if rel.is_absolute() or ".." in rel.parts or not photo.is_relative_to(source):
                raise ValueError("Original photo path escapes the frozen release")
            target = stage/rel
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(photo, target)
            manifest.append(row)
        counts = Counter(row["split"] for row in manifest)
        if counts["train"] < PILOT_TRAIN_MINIMUM or min(counts["dev"], counts["test"]) != PILOT_HOLDOUT_ROWS:
            raise ValueError(f"Co-registered pilot is too small: {dict(counts)}")
        payload = "".join(json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for x in manifest).encode()
        (stage/"manifest.jsonl").write_bytes(payload)
        rejection_bytes = "".join(json.dumps(x, sort_keys=True) + "\n" for x in excluded).encode()
        (stage/"excluded.private.jsonl").write_bytes(rejection_bytes)
        heldout = [row for row in original if row["split"] != "train"]
        if heldout != [row for row in manifest if row["split"] != "train"]:
            raise ValueError("Existing development or test rows changed")
        groups = {split: {x["group"] for x in manifest if x["split"] == split} for split in counts}
        if sum(map(len, groups.values())) != len(set().union(*groups.values())):
            raise ValueError("A photo group crosses a split")
        result = {"schema": 1, "counts": dict(counts), "groups": {s:len(ids) for s,ids in groups.items()},
                  "excluded": {reason: rejected[reason] for reason in ("no_clear_non_crowd_foreground",
                               "empty_mask_in_actual_crop", "full_mask_in_actual_crop")},
                  "excluded_receipt_sha256": sha256(rejection_bytes).hexdigest(),
                  "original_development_and_test_rows_exact": True, "mask_bytes": mask_bytes,
                  "source_manifest_sha256": manifest_sha, "annotation_sha256": annotation_sha,
                  "manifest_sha256": sha256(payload).hexdigest(), "train_and_dev_raw_photos_changed": False}
        if admit is not None:
            admitted_path = stage / "admitted.json"
            admitted = admit(stage, stage/"manifest.jsonl", result["manifest_sha256"], "pilot", admitted_path,
                             mask_required=True)
            if any(len(admitted[split]) != counts[split] for split in counts):
                raise ValueError("Installed loader changed the materialized split counts")
            # Admission verified the temporary tree; after rename the exact same files have this path.
            admitted["data_root"] = str(output)
            admitted_bytes = (json.dumps(admitted, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()
            admitted_path.write_bytes(admitted_bytes)
            result["admitted_sha256"] = sha256(admitted_bytes).hexdigest()
            result["admitted_counts"] = admitted["counts"]
        (stage/"receipt.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
        stage.rename(output)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("source", "annotations", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--manifest-sha", required=True)
    parser.add_argument("--annotations-sha", required=True)
    parser.add_argument("--admission-worker", type=Path, required=True)
    parser.add_argument("--admission-worker-sha", required=True)
    args = parser.parse_args()
    pinned(args.admission_worker, args.admission_worker_sha)
    spec = spec_from_file_location("qualified_sdxl_mask_admission", args.admission_worker)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    result = build_release(args.source, args.manifest_sha, args.annotations, args.annotations_sha, args.output, module.admit)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
