"""Prepare independent VizWiz images from complete ZIPs or verified downloader prefixes."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import stat
import struct
import sys
from zipfile import ZipFile
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cluster_node_heartbeat import write_snapshot
from collect_vizwiz_vqa_pilot import ANNOTATION_TRAIN_SHA256, ANNOTATION_ZIP_SHA256, IMAGES, TRAIN_NAME, labels
from prepare_m01_textvqa import file_hash, shared
from vlm_long_training.vizwiz import AUTH_SOURCE, VAL_IMAGES, VAL_NAME, val_annotations


SPLITS = {"train": (IMAGES, TRAIN_NAME), "val": (VAL_IMAGES, VAL_NAME)}
IMAGE_CAP = 16 << 20
HEADER = struct.Struct("<4s5H3I2H")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def indexed_prefix(file, limit, pattern):
    """Only accept fully available local-header records with CRC and known lengths."""
    names = set()
    while file.tell() + HEADER.size <= limit:
        head = file.read(HEADER.size)
        require(len(head) == HEADER.size, "VizWiz download prefix shrank")
        magic, _, flags, method, _, _, crc, packed, size, name_bytes, extra_bytes = HEADER.unpack(head)
        if magic in {b"PK\x01\x02", b"PK\x05\x06"}:
            break
        require(magic == b"PK\x03\x04" and not flags & ~0x800 and method in (0, 8), "Unsupported VizWiz ZIP local record")
        require(name_bytes and packed < 0xFFFFFFFF and size < 0xFFFFFFFF, "Unsupported ZIP64 local size")
        if file.tell() + name_bytes + extra_bytes + packed > limit:
            break
        member = file.read(name_bytes).decode("utf-8")
        name = Path(member).name
        file.seek(extra_bytes, 1)
        if not pattern.fullmatch(name) or size > IMAGE_CAP or packed > IMAGE_CAP:
            file.seek(packed, 1)
            continue
        require(name not in names and size > 0 and packed > 0, "Invalid or repeated image in VizWiz prefix")
        names.add(name)
        blob = file.read(packed)
        if method == 8:
            decoder = zlib.decompressobj(-zlib.MAX_WBITS)
            blob = decoder.decompress(blob, size + 1)
            require(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail, "Invalid ZIP compressed payload")
        require(len(blob) == size and zlib.crc32(blob) == crc, "VizWiz ZIP member CRC or size differs")
        yield name, blob


def source_images(directory, split, partial_limit):
    (suffix, size, etag), pattern = SPLITS[split]
    path = directory / (split + ".zip")
    if partial_limit is not None:
        bound = json.loads((directory / "partial.json").read_bytes())
        require(bound == {"etag": etag, "total": size,
                          "url": "https://vizwiz.cs.colorado.edu/VizWiz_final/" + suffix}, "VizWiz prefix binding differs")
        if not path.is_file():
            path = directory / "object.partial"
        require(path.is_file(), "Missing VizWiz archive prefix")
        stream = path.open("rb")
        try:
            require(0 < partial_limit <= size and os.fstat(stream.fileno()).st_size >= partial_limit, "VizWiz prefix still too small")
            yield from indexed_prefix(stream, partial_limit, pattern)
        finally:
            stream.close()
        return
    receipt = json.loads((directory / "receipt.json").read_bytes())
    require(receipt.get("state") == "complete" and receipt.get("bytes") == size and receipt.get("etag") == etag
            and file_hash(path) == receipt.get("sha256"), "VizWiz full archive receipt differs")
    with ZipFile(path) as archive:
        seen = set()
        for member in archive.infolist():
            name = Path(member.filename).name
            if not pattern.fullmatch(name) or name.startswith("._") or not 0 < member.file_size <= IMAGE_CAP:
                continue
            require(name not in seen and not stat.S_ISLNK(member.external_attr >> 16), "Duplicate ZIP member or symlink")
            seen.add(name)
            yield name, archive.read(member)


def target(row):
    question = row.get("question", "").strip()
    kind = row.get("answerable")
    require(type(kind) is int and kind in (0, 1) and question and "<image>" not in question, "Invalid VizWiz example")
    if not kind:
        return question, "unanswerable"
    votes = Counter(item["answer"].strip().lower() for item in row["answers"]
                    if item["answer_confidence"] != "no" and item["answer"].strip().lower() not in {"", "unanswerable"})
    if not votes:
        return None
    return question, min(votes, key=lambda answer: (-votes[answer], answer))


def jsonl_and_media(output, annotations, sources, *, minimum, cap, excluded=(), joint_answerability=False):
    from PIL import Image

    seen = set(excluded)
    media, rows, counts = {}, {}, {}
    for split in ("dev", "train"):
        image_dir = output / split
        image_dir.mkdir()
        written = 0
        total_rows = 0
        count = Counter()
        with (output / f"{split}.jsonl").open("x", encoding="utf-8", newline="\n") as sink:
            for name, payload in sources[split]:
                if name not in annotations[split]:
                    count["annotation_filtered"] += 1
                    continue
                row = annotations[split][name]
                answer = target(row)
                fingerprint = sha256(payload).hexdigest()
                if not answer or fingerprint in seen:
                    count["duplicate_or_unusable_answer"] += 1
                    continue
                with Image.open(BytesIO(payload)) as image:
                    require(image.format == "JPEG" and 0 < min(image.size) <= max(image.size) <= 6000, "Invalid VizWiz JPEG")
                    image.verify()
                question, answer_text = answer
                path = image_dir / name
                path.write_bytes(payload)
                seen.add(fingerprint)
                count["answerable" if row["answerable"] else "unanswerable"] += 1
                media[str(path)] = {"sha256": fingerprint, "asset_id": name, "split": split,
                                    "license": "CC BY 4.0", "source": AUTH_SOURCE}
                examples = [(question, answer_text)]
                if joint_answerability:
                    examples.append(("Given this image, is the following question answerable? Reply only answerable or unanswerable.\n"
                                     + question, "answerable" if row["answerable"] else "unanswerable"))
                for prompt, response in examples:
                    sink.write(json.dumps({"images": [str(path)], "messages": [
                        {"role": "user", "content": "<image>\n" + prompt}, {"role": "assistant", "content": response},
                    ]}, ensure_ascii=False) + "\n")
                    total_rows += 1
                written += 1
                if written == cap[split]:
                    break
        require(written >= minimum[split] and count["unanswerable"] and count["answerable"],
                f"VizWiz {split} lacks sufficient balanced independent rows: {written}, {dict(count)}")
        rows[split], counts[split] = total_rows, dict(count)
    write_snapshot(output / "media.json", media)
    return rows, counts


def materialize(output, assets, limits, minimum, cap, excluded, joint_answerability=False):
    path = assets / "vizwiz-vqa-annotations/Annotations.zip"
    blob = path.read_bytes()
    require(sha256(blob).hexdigest() == ANNOTATION_ZIP_SHA256, "VizWiz annotation ZIP differs from publisher revision")
    raw, train, annotation_rejects = labels(blob)
    require(sha256(raw).hexdigest() == ANNOTATION_TRAIN_SHA256, "VizWiz train annotation member differs")
    val = val_annotations(blob)
    sources, annotations = {}, {}
    for name, split in (("train", "train"), ("dev", "val")):
        directory = assets / ("vizwiz-vqa-" + split)
        shared(directory)
        sources[name] = source_images(directory, split, limits[name])
        annotations[name] = {record["image"]: record for record in train} if split == "train" else val
    old_images = set()
    for prior in excluded:
        shared(prior)
        old_images.update(name for line in prior.read_bytes().splitlines() for name in json.loads(line)["images"])
    output.mkdir(mode=0o700)
    rows, classes = jsonl_and_media(output, annotations, sources, minimum=minimum, cap=cap,
                                   excluded={file_hash(Path(path)) for path in old_images},
                                   joint_answerability=joint_answerability)
    write_snapshot(output / "data.json", {
        "schema": 1, "source": "VizWiz VQA", "version": "official-train-val-prefix-pilot-v1" if limits["train"] is not None
        else "official-train-val-v1", "model_key": "gemma", "rows": rows,
        "images": {split: count["answerable"] + count["unanswerable"] for split, count in classes.items()}, "classes": classes,
        "task": "answer_and_explicit_answerability" if joint_answerability else "answer_only",
        "annotation_rejects": annotation_rejects, "source_sha256": {str(path): ANNOTATION_ZIP_SHA256},
        "prefix_limits": limits, "excluded_prior_image_paths": len(old_images), "formal_blind_evaluation": False,
        "jsonl_sha256": {s: file_hash(output / f"{s}.jsonl") for s in rows}, "media_sha256": file_hash(output / "media.json"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude-prior-swift", type=Path, action="append", default=[])
    parser.add_argument("--joint-answerability", action="store_true")
    for split, minimum, cap in (("train", 64, 128), ("dev", 24, 48)):
        parser.add_argument(f"--{split}-prefix-bytes", type=int)
        parser.add_argument(f"--{split}-min", type=int, default=minimum)
        parser.add_argument(f"--{split}-cap", type=int, default=cap)
    args = parser.parse_args()
    limits = {s: getattr(args, s + "_prefix_bytes") for s in ("train", "dev")}
    minimum = {s: getattr(args, s + "_min") for s in limits}
    cap = {s: getattr(args, s + "_cap") for s in limits}
    require(all(0 < minimum[s] <= cap[s] for s in limits) and ((limits["train"] is None) == (limits["dev"] is None)),
            "Use both archive prefixes or both complete archives and a valid row range")
    output, assets = args.output.resolve(), args.assets.resolve(strict=True)
    shared(output.parent)
    shared(assets)
    materialize(output, assets, limits, minimum, cap, args.exclude_prior_swift, args.joint_answerability)


if __name__ == "__main__":
    main()
