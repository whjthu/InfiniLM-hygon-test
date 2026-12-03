"""Freeze a balanced two-task Swift dataset from pinned splits and protected images."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import os
import random
import re
import tempfile


def pinned(root, relative, expected=None):
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Pinned input is outside the shared project")
    if expected is not None and digest(path) != expected:
        raise ValueError(f"Pinned input changed: {path.name}")
    return path


def digest(path):
    hasher = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def image_id(root, name, digests):
    path = pinned(root, name)
    stat = path.stat()
    identity = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns
    if identity not in digests:
        digests[identity] = digest(path)
    return path, digests[identity]


def protected_images(root, specs, digests):
    names, hashes = set(), set()
    for item in specs:
        path = pinned(root, item["path"], item["sha256"])
        if item["format"] == "swift-jsonl":
            images = ((name, None) for row in jsonl(path) for name in row["images"])
        elif item["format"] == "indexed-json":
            payload = json.loads(path.read_bytes())
            images = ((row["image"], row["image_sha256"]) for row in payload["rows"])
        else:
            raise ValueError("Unknown protected image schema")
        for name, expected in images:
            media, sha = image_id(root, name, digests)
            if expected is not None and sha != expected:
                raise ValueError("Protected image changed")
            names.add(media.name)
            hashes.add(sha)
    return names, hashes


def select(rows, count, rng):
    groups = defaultdict(list)
    for item in rows:
        groups[item[2]].append(item)
    per_group = list(groups.values())
    rng.shuffle(per_group)
    for group in per_group:
        rng.shuffle(group)
    selected = []
    while per_group and len(selected) < count:
        next_groups = []
        for group in per_group:
            selected.append(group.pop())
            if len(selected) == count:
                return selected
            if group:
                next_groups.append(group)
        per_group = next_groups
    raise ValueError("Insufficient disjoint rows for the registered task dose")


def prepare(project, spec, output):
    if output.exists() or not output.is_relative_to(project) or len(spec["sources"]) != 2:
        raise ValueError("Need a fresh shared run and two pinned sources")
    rng = random.Random(spec["seed"])
    cache = {}
    excluded_names, excluded_hashes = protected_images(project, spec["protected"], cache)
    final = dict(train=[], dev=[])
    task_counts, all_paths, split_names, split_hashes = {}, {}, {}, {}
    for item in spec["sources"]:
        receipt = json.loads(pinned(project, item["receipt"], item["sha256"]).read_bytes())
        counts = {}
        for split in final:
            source = pinned(project, item["manifests"][split], receipt["jsonl_sha256"][split])
            candidates, skipped, row_count = [], 0, 0
            for row in jsonl(source):
                row_count += 1
                image, = row["images"]
                user, answer = row["messages"]
                if ((user["role"], answer["role"]) != ("user", "assistant")
                        or not user["content"].startswith("<image>") or not answer["content"].strip()):
                    raise ValueError("Unexpected Swift prompt or target")
                media, sha = image_id(project, image, cache)
                if not re.fullmatch(r"[a-f0-9]{16}\.jpg", media.name):
                    raise ValueError("Photo filename does not match the production entrypoint")
                if media.name in excluded_names or sha in excluded_hashes:
                    skipped += 1
                    continue
                if (split_names.setdefault(media.name, split) != split
                        or split_hashes.setdefault(sha, split) != split):
                    raise ValueError("Image ID or content crosses train/development")
                prior, prior_sha = all_paths.setdefault(media.name, (media, sha))
                if prior_sha != sha:
                    raise ValueError("One image ID has conflicting source bytes")
                candidates.append((row["messages"], prior, sha))
            if row_count != receipt["rows"][split]:
                raise ValueError("The registered source row count changed")
            selected = select(candidates, spec["train_rows_per_task"], rng) if split == "train" else candidates
            counts[split] = dict(selected=len(selected), source=row_count, protected_excluded=skipped,
                                 images=len({item[2] for item in selected}))
            final[split].extend(selected)
        task_counts[item["task"]] = counts
    if any(not values for values in final.values()):
        raise ValueError("The registered mixture has an empty split")
    with tempfile.TemporaryDirectory(prefix=".vlm-mixture-", dir=output.parent) as directory:
        staging = Path(directory) / "data"
        images = staging / "images"
        images.mkdir(parents=True)
        linked, pins = set(), {}
        for split, rows in final.items():
            rng.shuffle(rows)
            manifest = staging / f"{split}.jsonl"
            with manifest.open("x", encoding="utf-8", newline="\n") as stream:
                for messages, media, _ in rows:
                    if media.name not in linked:
                        os.link(media, images / media.name)
                        linked.add(media.name)
                    row = dict(images=[str(output / "data/images" / media.name)], messages=messages)
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            pins[split] = digest(manifest)
        result = dict(schema=1, contract="balanced-two-image-tasks-v1", rows={k: len(v) for k, v in final.items()},
                      jsonl_sha256=pins, images=len(linked), tasks=task_counts, seed=spec["seed"],
                      protected=dict(image_names=len(excluded_names), content_ids=len(excluded_hashes)),
                      source_receipts={item["task"]: item["sha256"] for item in spec["sources"]})
        (staging / "data.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        output.mkdir(mode=0o700)
        staging.rename(output / "data")
    return dict(result, receipt_sha256=digest(output / "data/data.json"))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "spec", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--spec-sha256", required=True)
    args = parser.parse_args()
    root = args.project.resolve(strict=True)
    spec_path = pinned(root, args.spec, args.spec_sha256)
    spec = json.loads(spec_path.read_bytes())
    if spec["schema"] != 1:
        parser.error("Unsupported mixture specification")
    print(json.dumps(prepare(root, spec, args.output.resolve()), ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
