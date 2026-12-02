"""Create shared-disk Swift inputs and an independent image-level TextOCR blind set."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from textocr_join import checked_source, media_index, sha256, word_boxes


GRID = 4
LIMIT = 12
NORMALIZED = 1000


def region_rows(image, ident, size, annotations):
    width, height = size
    buckets = defaultdict(list)
    for word in annotations:
        poly = word["points"]
        x1, x2 = min(poly[::2]), max(poly[::2])
        y1, y2 = min(poly[1::2]), max(poly[1::2])
        if x2 <= x1 or y2 <= y1:
            continue
        xmid, ymid = (x1 + x2) / 2, (y1 + y2) / 2
        column = min(GRID - 1, int(xmid / width * GRID))
        row = min(GRID - 1, int(ymid / height * GRID))
        coords = (x1 / width, y1 / height, x2 / width, y2 / height)
        point = [round(NORMALIZED * value) for value in coords]
        if point[0] < point[2] and point[1] < point[3]:
            buckets[row, column].append({"bbox": point, "text": word["text"]})
    for row in range(GRID):
        for column in range(GRID):
            found = sorted(buckets[row, column], key=lambda obj: (
                obj["bbox"][1], obj["bbox"][0], obj["bbox"][3], obj["bbox"][2], obj["text"]))
            selected = [word for word in found[:LIMIT]]
            index = f"{row + 1},{column + 1}"
            prompt = ("<image>\nDivide the whole image into an equal 4-by-4 grid. "
                      f"Read the legible words whose box centers are in grid cell {index} "
                      "(row,column, one-based counting from the top left). Report at most 12 "
                      "words, sorted by top edge then left edge. For each include bbox "
                      "[left,top,right,bottom] in 0 to 1000 image coordinates and exact text. "
                      "Output only a JSON array of objects with keys bbox and text, or [].")
            yield f"{ident}:{index}", {"images": [str(image)], "messages": [
                {"role": "user", "content": prompt}]}, selected, len(found) - len(selected)


def line(stream, payload):
    stream.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")


def prepare_split(data_path, blind_dir, split, source, images, excluded, blind_count):
    dump = json.loads(source.read_bytes())
    counts, valid = word_boxes(dump, images, excluded)
    blind_ids = set(sorted(valid, key=lambda ident: hashlib.sha256(
        f"textocr-grid-v1:official-validation:{ident}".encode("ascii")).digest())[:blind_count])
    if split == "dev" and (len(blind_ids) != blind_count or len(valid) <= blind_count):
        raise ValueError("Cannot separate full blind and development image lists")
    stats = Counter()
    fitted = set()
    with (data_path / f"{split}.jsonl").open("x", encoding="utf-8", newline="\n") as swift:
        with (blind_dir / f"{split}-inputs.jsonl").open("x", encoding="utf-8", newline="\n") as queries, \
                (blind_dir / f"{split}-gold.jsonl").open("x", encoding="utf-8", newline="\n") as labels:
            for ident, words in sorted(valid.items()):
                info = dump["imgs"][ident]
                rows = region_rows(images[ident], ident, (info["width"], info["height"]), words)
                wrote_empty = False
                for key, row, target, crowded in rows:
                    if ident in blind_ids:
                        line(queries, {"id": key, **row})
                        line(labels, {"id": key, "image_id": ident, "words": target,
                                      "words_over_limit": crowded})
                        stats["blind_rows"] += 1
                        stats["blind_words"] += len(target)
                        stats["blind_words_over_limit"] += crowded
                        continue
                    if not target and wrote_empty:
                        continue
                    wrote_empty |= not target
                    row["messages"].append({"role": "assistant",
                                            "content": json.dumps(target, ensure_ascii=False, separators=(",", ":"))})
                    line(swift, row)
                    fitted.add(ident)
                    stats["rows"] += 1
                    stats["target_words"] += len(target)
                    stats["target_words_over_limit"] += crowded
    stats["images"] = len(fitted)
    stats["blind_images"] = len(blind_ids)
    stats["source_usable_images"] = counts["usable_images"]
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--train-sha256", required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--dev-sha256", required=True)
    parser.add_argument("--blind-images", type=int, default=1000)
    args = parser.parse_args()
    project, prepared, media = (p.resolve(strict=True) for p in (args.project, args.prepared, args.media_root))
    sources = {s: checked_source(getattr(args, s).resolve(strict=True), getattr(args, s + "_sha256"))
               for s in ("train", "dev")}
    output = args.output.resolve()
    if not all(p.is_relative_to(project) for p in (output, prepared, media, *sources.values())):
        parser.error("Use the shared project root for all inputs and outputs")
    if args.blind_images < 1000:
        parser.error("At least 1000 independent images are required")
    photos = media_index(prepared, media)
    output.mkdir()
    data, blind = output / "data", output / "blind"
    for directory in (data, blind):
        directory.mkdir()
    (data / "images").symlink_to(media, target_is_directory=True)
    stats = {}
    for s, other in (("train", "dev"), ("dev", "train")):
        stats[s] = prepare_split(data, blind, s, sources[s], photos[s], photos[other],
                                 args.blind_images if s == "dev" else 0)
    manifest = {
        "schema": 1, "source": "TextOCR v0.1 TextVQA media spatial regions",
        "model_key": "qwen3_vl", "contract": "textocr-grid-v1", "license": "CC BY 4.0 annotations",
        "rows": {s: stats[s]["rows"] for s in stats},
        "images": {s: stats[s]["images"] for s in stats}, "stats": stats,
        "jsonl_sha256": {s: sha256(data / f"{s}.jsonl") for s in stats},
        "annotations_sha256": {s: getattr(args, s + "_sha256") for s in sources},
        "blind_inputs_sha256": sha256(blind / "dev-inputs.jsonl"),
        "blind_gold_sha256": sha256(blind / "dev-gold.jsonl"),
        "split_unit": "Open Images ID from frozen TextVQA split",
        "format": {"grid": GRID, "target_limit_per_region": LIMIT, "box_extent": NORMALIZED}
    }
    (data / "data.json").write_text(json.dumps(manifest, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"manifest_sha256": sha256(data / "data.json"), **manifest}, ensure_ascii=False))


if __name__ == "__main__":
    main()
