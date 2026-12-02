"""Materialize manifest-bound datasets for production trainer entry points."""

from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfile


SPLITS = ("train", "dev", "test")
MODELS = ("minicpm", "sdxl", "zimage", "hunyuanvideo")
IMAGES = {".jpg", ".jpeg", ".png", ".webp"}


def inside(root, value):
    spec = Path(value)
    path = (root / spec).resolve()
    if not value or spec.is_absolute() or ".." in spec.parts or not path.is_relative_to(root):
        raise ValueError("Data path escapes the shared input root")
    return path


def file_hash(path):
    if not path.is_file():
        raise ValueError(f"Missing regular file: {path.name}")
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    serialized = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"
    work = path.with_name("." + path.name + ".new")
    work.write_text(serialized, encoding="utf-8")
    work.replace(path)


def text(value, name):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"Empty or invalid {name}")
    return value.strip()


def pinned(root, path, digest):
    target = inside(root, path)
    if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest) or file_hash(target) != digest:
        raise ValueError(f"Byte pin mismatch: {target.name}")
    return target


def image_shape(path):
    from PIL import Image

    with Image.open(path) as image:
        width, height = image.size
        if not 0 < width * height <= 8192**2:
            raise ValueError(f"Unexpected image extent: {path.name}")
        image.verify()
    return width, height


def read_manifest(path):
    with path.open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Expected a nonempty JSONL dataset manifest")
    return rows


def prepare(spec, root):
    model = spec["model"]
    if model not in MODELS:
        raise ValueError("Unknown dataset model")
    source = Path(spec["source_root"]).resolve(strict=True)
    manifest_root = Path(spec.get("manifest_root", source)).resolve(strict=True)
    manifest = pinned(manifest_root, spec["manifest"], spec["manifest_sha256"])
    rows = read_manifest(manifest)
    ids, digests, counts, groups = set(), {}, Counter(), {}
    by_split = {split: [] for split in SPLITS}
    for row in rows:
        ident, group = text(row["id"], "sample ID"), text(row["group"], "source group")
        split = row["split"]
        if ident in ids or split not in by_split:
            raise ValueError("Duplicate sample or unknown split")
        if groups.setdefault(group, split) != split:
            raise ValueError("One asset group appears across splits")
        for key in ("source", "license"):
            text(row[key], key)
        digest = row["sha256"]
        path = pinned(source, row["file"], digest)
        if path.suffix.lower() not in ({".mp4", ".json"} if model == "hunyuanvideo" else IMAGES):
            raise ValueError("Unsupported input format")
        if digests.setdefault(digest, split) != split:
            raise ValueError("Identical input bytes appear across splits")
        if model != "hunyuanvideo":
            shape = image_shape(path)
            if "mask" in row and image_shape(pinned(source, row["mask"], row["mask_sha256"])) != shape:
                raise ValueError(f"Unaligned mask: {ident}")
        elif path.suffix.lower() == ".json":
            row = {**row, "frames": video_frames(source, path)}
        if "cache" in row:
            row = {**row, "cache": pinned(source, row["cache"], row["cache_sha256"]).as_posix()}
            counts[split + "_caches"] += 1
        counts[split] += 1
        ids.add(ident)
        by_split[split].append((row, path))
    for key, actual in (("minimum_rows", counts), ("minimum_groups", Counter(groups.values()))):
        for split, minimum in spec.get(key, {}).items():
            if type(minimum) is not int or minimum < 0 or split not in SPLITS or actual[split] < minimum:
                raise ValueError(f"{key}: {split} has {actual[split]}, needs {minimum}")
    if not counts["train"]:
        raise ValueError("Empty training split")
    data = root / "dataset"
    data.mkdir(exist_ok=True)
    names = {split: export(model, data, split, records) for split, records in by_split.items()}
    state = dict(schema=1, model=model, manifest_sha256=spec["manifest_sha256"],
                 rows={s: counts[s] for s in SPLITS},
                 cached_rows={s: counts[s + "_caches"] for s in SPLITS},
                 groups={s: sum(v == s for v in groups.values()) for s in SPLITS},
                 outputs={s: p.relative_to(root).as_posix() for s, p in names.items()},
                 output_sha256={s: file_hash(p) for s, p in names.items()})
    write(data / "receipt.json", state)
    return state


def export(model, output, split, rows):
    if model == "sdxl":
        directory = output / split
        directory.mkdir(exist_ok=True)
        records = []
        for row, path in rows:
            name = sha256(row["id"].encode()).hexdigest() + path.suffix.lower()
            target = directory / name
            asset = target if target.is_file() else target.with_name("." + name + ".new")
            if asset != target:
                copyfile(path, asset)
            if file_hash(asset) != row["sha256"]:
                raise ValueError("SDXL materialized asset differs")
            if asset != target:
                asset.replace(target)
            records.append(dict(file_name=name, text=text(row["caption"], "caption")))
        result = directory / "metadata.jsonl"
        write_rows(result, records)
        return result
    if model == "zimage":
        result = output / f"{split}.csv"
        temporary = result.with_suffix(".new")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image", "prompt"))
            for row, path in rows:
                writer.writerow((path.as_posix(), text(row["caption"], "caption")))
        temporary.replace(result)
        return result
    result = output / f"{split}.jsonl"
    if model == "minicpm":
        write_rows(result, (dict(images=[path.as_posix()], messages=[
            dict(role="user", content="<image>" + text(row["question"], "question")),
            dict(role="assistant", content=text(row["answer"], "answer"))
        ]) for row, path in rows))
    else:
        write_rows(result, (dict(media=path.as_posix(), frames=row.get("frames"), prompt=text(row["caption"], "caption"),
                                 metadata=row.get("metadata"), cache=row.get("cache")) for row, path in rows))
    return result


def write_rows(path, rows):
    temp = path.with_name("." + path.name + ".new")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def existing_sdxl(receipt):
    document = json.loads(receipt.read_bytes())
    if document.get("schema") != "sdxl-polyhaven-silhouette-preparation-v1":
        raise ValueError("Unexpected SDXL source receipt")
    for split, portion in document["records"].items():
        for row in portion["members"]:
            name = row["file_name"]
            yield dict(id=f"{row['asset']}/{name}", group=row["family"], split=split,
                       file=f"{split}/images/{name}", sha256=row["image"]["SHA256"],
                       mask=f"{split}/masks/{name}", mask_sha256=row["mask"]["SHA256"], caption=row["text"],
                       source=f"https://api.polyhaven.com/files/{row['asset']}", license=document["license"])


def existing_hunyuan(receipt):
    document = json.loads(receipt.read_bytes())
    if document.get("full_media_gate") is not True:
        raise ValueError("Source video media gate did not pass")
    for row in document["clips"]:
        yield dict(id=row["asset"], group=row["family"], split=row["split"],
                   file=f"{row['split']}/{row['asset']}/clip.json", sha256=row["clip"]["SHA256"],
                   caption=row["caption"], source=row["source"], license=row["license"])


def existing_zimage(receipt, license_id):
    source = receipt.parent.resolve()
    contract = json.loads(receipt.read_bytes())
    if not contract.get("passed") or contract.get("blind_media_read") is not False:
        raise ValueError("Expected the successful Style18 data-only result")
    binding_path = pinned(source, "data-binding-private.json", contract["data_binding"]["SHA256"])
    binding = json.loads(binding_path.read_bytes())
    indexed = {row["dataset_relative"]: row for row in binding["images"]}
    for split in ("train", "dev"):
        metadata = pinned(source, split + "/metadata.csv", contract["metadata"][split]["SHA256"])
        with metadata.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                relative = split + "/" + row["image"]
                record = indexed[relative]
                yield dict(id=relative, group=record["group"], split=split, file=relative,
                           sha256=record["source"]["SHA256"], caption=row["prompt"],
                           source="project:USGS-Style18-render", license=text(license_id, "media license"))


def video_frames(source, path):
    doc = json.loads(path.read_bytes())
    frames = doc["frames"]
    if [frame["index"] for frame in frames] != list(range(len(frames))) or not frames:
        raise ValueError("Video frame sequence is missing or incorrectly ordered")
    output = []
    for frame in frames:
        raw = pinned(source, (path.parent.relative_to(source) / frame["name"]).as_posix(), frame["pin"]["SHA256"])
        if image_shape(raw) != (doc["width"], doc["height"]):
            raise ValueError("Unexpected video frame size")
        output.append(dict(file=raw.as_posix(), azimuth=frame["azimuth_degrees"], fps=doc["fps"]))
    return output
