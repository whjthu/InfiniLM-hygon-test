"""Materialize original COCO captions and fully present JPEGs from the shared cache."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile
import json
import os
import re
import struct
import zlib

from data import admit, digest, identity, rows, write


TERMS = "https://cocodataset.org/dataset/termsofuse.htm"
LICENSE_URL = "https://creativecommons.org/licenses/by/2.0/"
ARCHIVES = {"annotations": ("annotations_trainval2017.zip", "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"),
            "val": ("val2017.zip", "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05")}
POPE = {"random": "ac25245170b975a5bdf9080b23fd431dfe6be458bc038259c1f4f09a6bef7994",
        "popular": "72c1a8ad45d0c13514f5f22598261df41d3b533854d29682e924db50ed8aa753",
        "adversarial": "420b3407db1fa9f1187a805dca41cb7b97fd91504e6c2179706188c107fb8ef8"}
TRAIN_BINDING = {"url": "https://fast-ai-coco.s3.amazonaws.com/train2017.zip", "total": 19336861798,
                 "etag": '"62ff7d7fbcc7e0c0604cbb0f9047ce77-2306"'}
LOCAL = struct.Struct("<4s5H3I2H")
MAX_IMAGE = 16 << 20


def file_pin(path, expected):
    if digest(path) != expected:
        raise ValueError(f"COCO input does not match its receipt: {path}")
    return {"path": str(path), "sha256": expected, "bytes": path.stat().st_size}


def prefix_images(stream, limit, eligible):
    while stream.tell() + LOCAL.size <= limit:
        offset = stream.tell()
        magic, _, flags, method, _, _, crc, packed, size, name_size, extra_size = LOCAL.unpack(stream.read(LOCAL.size))
        if magic in {b"PK\x01\x02", b"PK\x05\x06"}:
            return
        if (magic != b"PK\x03\x04" or flags & ~0x800 or method not in (0, 8) or not name_size
                or packed == 0xffffffff or size == 0xffffffff):
            raise ValueError(f"Unsupported COCO ZIP local member at offset {offset}")
        if stream.tell() + name_size + extra_size + packed > limit:
            return
        name = stream.read(name_size).decode("utf-8")
        stream.seek(extra_size, 1)
        if name not in eligible:
            stream.seek(packed, 1)
            continue
        if not (0 < packed <= MAX_IMAGE and 0 < size <= MAX_IMAGE):
            raise ValueError(f"Unsafe COCO JPEG size: {name}")
        raw = stream.read(packed)
        if method == 8:
            decoder = zlib.decompressobj(-zlib.MAX_WBITS)
            raw = decoder.decompress(raw, size + 1)
            if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
                raise ValueError(f"Invalid COCO ZIP compressed bytes: {name}")
        if len(raw) != size or zlib.crc32(raw) != crc:
            raise ValueError(f"COCO JPEG size or CRC mismatch: {name}")
        yield name, raw, {"zip_member": name, "zip_local_offset": offset, "zip_crc32": f"{crc:08x}"}


def captions(archive, split):
    raw = archive.read(f"annotations/captions_{split}2017.json")
    data = json.loads(raw)
    license_row, = [row for row in data["licenses"] if row["id"] == 4]
    if license_row["url"].rstrip("/").removeprefix("http://").removeprefix("https://") != "creativecommons.org/licenses/by/2.0":
        raise ValueError("COCO license table changed")
    first = {}
    for row in data["annotations"]:
        previous = first.get(row["image_id"])
        if row["caption"].strip() and (previous is None or row["id"] < previous["id"]):
            first[row["image_id"]] = row
    eligible = {}
    for item in data["images"]:
        source = urlsplit(item.get("flickr_url", ""))
        key = item["id"]
        if item["license"] != 4 or key not in first or source.scheme not in {"http", "https"}:
            continue
        host = source.hostname or ""
        parts = source.path.strip("/").split("/")
        if host in {"flickr.com", "www.flickr.com"} and len(parts) >= 3 and parts[0] == "photos":
            attribution = {"creator_flickr_id": parts[1], "photo_page": item["flickr_url"]}
        elif host.endswith(".staticflickr.com") and (match := re.fullmatch(r"(\d+)_[a-zA-Z0-9_]+\.jpg", parts[-1])):
            attribution = {"photo_page": f"https://www.flickr.com/photo.gne?id={match[1]}"}
        else:
            continue
        eligible[f"{split}2017/{item['file_name']}"] = (item, first[key], attribution)
    return eligible, sha256(raw).hexdigest()


def convert(root, staging, destination, emit_rows, *, limits=None, scope="smoke", reuse_from=None):
    from PIL import Image

    limits = {"train": 64, "dev": 16, "test": 16} if limits is None else dict(limits)
    if set(limits) != {"train", "dev", "test"} or any(type(n) is not int or n <= 0 for n in limits.values()):
        raise ValueError("Expected positive independent image counts for train, dev and test")
    cache = root / "datasets/domain-public-v1"
    paths = {key: cache / ("coco-2017-" + key) / name for key, (name, _) in ARCHIVES.items()}
    inputs = {key: file_pin(paths[key], sha) for key, (_, sha) in ARCHIVES.items()}
    protected_ids = set()
    for arm, sha in POPE.items():
        path = cache / ("pope-coco-" + arm) / f"coco_pope_{arm}.json"
        inputs["pope_" + arm] = file_pin(path, sha)
        questions = rows(path)
        if len(questions) != 3000:
            raise ValueError(f"Wrong POPE arm size: {arm}")
        for question in questions:
            match = re.fullmatch(r"COCO_val2014_(\d{12})\.jpg", Path(question["image"]).name)
            if not match:
                raise ValueError(f"Unrecognized original POPE image: {question['image']}")
            protected_ids.add(int(match[1]))
    if len(protected_ids) != 500:
        raise ValueError("Original POPE image roster differs")

    with ZipFile(paths["annotations"]) as archive:
        train, train_sha = captions(archive, "train")
        val, val_sha = captions(archive, "val")
    observed_val_protected = set()
    with ZipFile(paths["val"]) as archive:
        names = set(archive.namelist())
        for image_id in sorted(protected_ids):
            member = f"val2017/{image_id:012d}.jpg"
            if member in names:
                observed_val_protected.add(sha256(archive.read(member)).hexdigest())

    excluded, accepted = Counter(), Counter()
    images, chosen_ids, manifest = set(observed_val_protected), set(protected_ids), []
    for split in limits:
        (staging / split).mkdir()

    def add(split, raw, meta, record):
        item, caption, attribution = record
        ident = item["id"]
        if ident in chosen_ids:
            excluded["protected_or_seen_coco_id"] += 1
            return
        pin = sha256(raw).hexdigest()
        if pin in images:
            excluded["protected_or_duplicate_content"] += 1
            return
        with Image.open(BytesIO(raw), formats=("JPEG",)) as image:
            if image.size != (item["width"], item["height"]):
                raise ValueError(f"COCO publisher dimensions differ: {ident}")
            image.verify()
        name = f"{split}/{ident:012d}.jpg"
        source = reuse_from / name if reuse_from is not None else None
        target = staging / name
        if source is not None and source.is_file():
            if source.is_symlink() or digest(source) != pin:
                raise ValueError(f"Previously materialized COCO image differs: {ident}")
            os.link(source, target)
        else:
            with target.open("xb") as stream:
                stream.write(raw)
        chosen_ids.add(ident)
        images.add(pin)
        accepted[split] += 1
        manifest.append({"id": f"coco-{ident}", "group": f"coco-{ident}", "split": split,
                         "file": name, "sha256": pin, "caption": caption["caption"], "official_caption_id": caption["id"],
                         "official_image_id": ident, "license": "CC-BY-2.0", "license_url": LICENSE_URL,
                         "source": item["flickr_url"], "publisher_image_url": item["coco_url"],
                         "attribution": attribution, **meta})

    with ZipFile(paths["val"]) as archive:
        for name, record in sorted(val.items()):
            split = "test" if int(identity(["sdxl-val-v1", record[0]["id"]]), 16) % 2 else "dev"
            if accepted[split] < limits[split]:
                member = archive.getinfo(name)
                if not 0 < member.file_size <= MAX_IMAGE:
                    raise ValueError(f"Invalid COCO validation JPEG size: {name}")
                add(split, archive.read(member), {"zip_member": name, "zip_crc32": f"{member.CRC:08x}"}, record)
            if all(accepted[part] == limits[part] for part in ("dev", "test")):
                break

    folder = cache / "coco-2017-train"
    binding_file = folder / "partial.json"
    binding_raw = binding_file.read_bytes()
    if json.loads(binding_raw) != TRAIN_BINDING:
        raise ValueError("Train archive download prefix source binding changed")
    archive_file = folder / "object.partial"
    try:
        stream = archive_file.open("rb")
    except FileNotFoundError:
        archive_file = folder / "train2017.zip"
        stream = archive_file.open("rb")
    with stream:
        limit = os.fstat(stream.fileno()).st_size
        if not 0 < limit <= TRAIN_BINDING["total"]:
            raise ValueError("Missing contiguous COCO train archive prefix")
        for name, raw, meta in prefix_images(stream, limit, train):
            add("train", raw, meta, train[name])
            if accepted["train"] == limits["train"]:
                break
    if dict(accepted) != limits:
        raise ValueError(f"Insufficient complete, licensed COCO training entries: {dict(accepted)}")

    emit_rows(staging / "pope-excluded-ids.jsonl", ({"coco_image_id": ident} for ident in sorted(protected_ids)))
    manifest_file = staging / "manifest.jsonl"
    emit_rows(manifest_file, sorted(manifest, key=lambda row: (row["split"], row["id"])))
    admission_file = staging / "admitted.json"
    admitted = admit(staging, manifest_file, digest(manifest_file), scope, admission_file)
    admitted["data_root"] = str(destination)
    write(admission_file, admitted)
    inputs["train_prefix"] = {"path_at_verification": str(archive_file), "observed_contiguous_bytes": limit,
                              "binding_path": str(binding_file), "binding_sha256": sha256(binding_raw).hexdigest(),
                              "asset_identity": TRAIN_BINDING, "selected_member_manifest_sha256": digest(manifest_file)}
    return {"counts": admitted["counts"], "inputs": inputs,
            "annotation_members_sha256": {"train": train_sha, "val": val_sha},
            "licenses": {"CC-BY-2.0": len(manifest)}, "annotation_license": "CC-BY-4.0", "source": TERMS,
            "group_basis": "publisher_image_id_and_exact_content", "verification_failures": 0,
            "excluded": dict(excluded), "pope_id_roster_size": len(protected_ids),
            "pope_ids_with_val2017_sha256": len(observed_val_protected),
            "attribution_creator_ids_present": sum("creator_flickr_id" in row["attribution"] for row in manifest),
            "entry": {"format": "sdxl_manifest_jsonl", "data_root": str(destination),
                      "manifest": str(destination / manifest_file.name), "admitted_file": admission_file.name},
            "pending": (["10000_training_images"] if limits["train"] < 10000 else [])
                       + (["256_dev_and_256_test_images"] if min(limits["dev"], limits["test"]) < 256 else [])
                       + (["full_train_archive"] if limit < TRAIN_BINDING["total"] else [])}


def emit_jsonl(path, entries):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for record in entries:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def publish(root, destination, limits, scope, reuse_from=None):
    if not destination.is_relative_to(root) or destination.exists():
        raise ValueError("A new data release must stay below the shared project")
    if reuse_from is not None and not reuse_from.is_relative_to(root):
        raise ValueError("A reusable extraction must stay below the shared project")
    staging = destination.with_name("." + destination.name + ".incomplete")
    staging.mkdir(mode=0o700)
    receipt = convert(root, staging, destination, emit_jsonl, limits=limits, scope=scope, reuse_from=reuse_from)
    manifest = staging / "manifest.jsonl"
    receipt.update(schema=1, scope=scope, manifest_sha256=digest(manifest),
                   outputs={"manifest.jsonl": {"sha256": digest(manifest)}})
    write(staging / "receipt.json", receipt)
    staging.rename(destination)
    return {"counts": receipt["counts"], "receipt_sha256": digest(destination / "receipt.json"),
            "manifest_sha256": receipt["manifest_sha256"], "scope": scope}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scope", choices=("smoke", "pilot", "long"), required=True)
    parser.add_argument("--reuse-extraction", type=Path)
    for split in ("train", "dev", "test"):
        parser.add_argument(f"--{split}", type=int, required=True)
    args = parser.parse_args()
    limits = {split: getattr(args, split) for split in ("train", "dev", "test")}
    prior = args.reuse_extraction.resolve(strict=True) if args.reuse_extraction else None
    print(json.dumps(publish(args.root.resolve(strict=True), args.output.resolve(), limits, args.scope, prior), allow_nan=False))


if __name__ == "__main__":
    main()
