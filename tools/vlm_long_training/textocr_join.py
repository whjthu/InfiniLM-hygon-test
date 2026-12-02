"""Join pinned TextOCR polygons to already prepared TextVQA photographs."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re


SPLITS = ("train", "dev")
IMAGE_ID = re.compile(r"[0-9a-f]{16}\Z")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_source(path, expected):
    if not re.fullmatch(r"[0-9a-f]{64}", expected) or sha256(path) != expected:
        raise ValueError(f"Source hash differs: {path.name}")
    return path


def media_index(prepared, media_root):
    manifest = json.loads((prepared / "data.json").read_bytes())
    photos = {}
    for split in SPLITS:
        path = checked_source(prepared / f"{split}.jsonl", manifest["jsonl_sha256"][split])
        items = photos[split] = {}
        rows = 0
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                (image,) = json.loads(line)["images"]
                image = Path(image)
                if not image.is_absolute() or not image.is_relative_to(media_root) or not IMAGE_ID.fullmatch(image.stem):
                    raise ValueError("Image outside the approved shared TextVQA photo root")
                if items.setdefault(image.stem, image) != image:
                    raise ValueError("One TextVQA image id has multiple paths")
                rows += 1
        if rows != manifest["rows"][split] or len(items) != manifest["images"][split]:
            raise ValueError("TextVQA row or image count differs from its receipt")
    if set(photos["train"]) & set(photos["dev"]):
        raise ValueError("TextVQA split shares image ids")
    return photos


def word_boxes(dump, shared, excluded):
    counts = Counter(source_images=len(dump["imgs"]), source_words=len(dump["anns"]))
    counts["cross_split_ids"] = len(set(dump["imgs"]) & set(excluded))
    matching = set(dump["imgs"]) & set(shared)
    counts["same_split_ids"] = len(matching)
    matching = {key for key in matching if shared[key].is_file()}
    counts["existing_media"] = len(matching)
    words = defaultdict(list)
    for annotation in dump["anns"].values():
        ident = annotation["image_id"]
        if ident not in matching:
            continue
        word = annotation["utf8_string"].strip()
        if not word or word == ".":
            counts["unreadable"] += 1
            continue
        info = dump["imgs"][ident]
        size = (info["width"], info["height"])
        points = annotation["points"]
        if any(type(n) is not int or n <= 0 for n in size):
            raise ValueError("Invalid image dimensions")
        if len(points) < 6 or len(points) % 2 or any(
            type(value) not in {int, float} or not math.isfinite(value) or not 0 <= value <= size[index % 2]
            for index, value in enumerate(points)
        ):
            counts["invalid_polygons"] += 1
            continue
        words[ident].append({"text": word, "points": points})
        counts["usable_words"] += 1
        counts["non_ascii_words"] += int(not word.isascii())
    counts["usable_images"] = len(words)
    return counts, words


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    for split in SPLITS:
        parser.add_argument(f"--{split}", type=Path, required=True)
        parser.add_argument(f"--{split}-sha256", required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    prepared = args.prepared.resolve(strict=True)
    media_root = args.media_root.resolve(strict=True)
    if not all(path.is_relative_to(project) for path in (prepared, media_root, args.train.resolve(), args.dev.resolve())):
        parser.error("All inputs must be under the shared project")
    photos = media_index(prepared, media_root)
    receipt = {"schema": 1, "source": "TextOCR v0.1 joins frozen TextVQA 0.5.1", "splits": {}}
    for split, other in (("train", "dev"), ("dev", "train")):
        digest = getattr(args, split + "_sha256")
        path = checked_source(getattr(args, split), digest)
        counts, _ = word_boxes(json.loads(path.read_bytes()), photos[split], photos[other])
        receipt["splits"][split] = {"annotation_sha256": digest, **counts}
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
