"""Reuse the M01 publisher cache for a MiniCPM OCR control with a locked image split."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_m01_textvqa import ASSETS, file_hash


SEED = "minicpm-textvqa-v1"


def records(path):
    return json.loads(path.read_bytes())["data"]


def group_id(row):
    p = Path(row["images"][0])
    if not p.is_absolute():
        raise ValueError("Expected absolute paths in the original prepared TextVQA data")
    return p.stem


def prepared(source, root, annotations):
    source = source.resolve(strict=True)
    root.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((source / "data.json").read_bytes())
    if manifest["source"] != "TextVQA 0.5.1":
        raise ValueError("Source is not the frozen publisher TextVQA release")
    for split in ("train", "dev"):
        dataset.pinned(source, split + ".jsonl", manifest["jsonl_sha256"][split])
    if file_hash(annotations) != ASSETS["dev.json"][2]:
        raise ValueError("Official validation annotations changed")
    train = list(dataset.read_manifest(source / "train.jsonl"))
    train_ids = {group_id(row) for row in train}
    dev_media = {}
    for row in dataset.read_manifest(source / "dev.jsonl"):
        image_id = group_id(row)
        p = dataset.inside(source, Path(row["images"][0]).relative_to(source).as_posix())
        if not p.is_file() or dev_media.setdefault(image_id, p) != p or image_id in train_ids:
            raise ValueError("Invalid or cross-split original TextVQA image group")
    if not train_ids or not dev_media:
        raise ValueError("Original TextVQA inputs are missing")
    train_paths = {Path(row["images"][0]) for row in train}
    train_groups = {}
    for path in sorted(train_paths):
        rel = path.relative_to(source).as_posix()
        train_groups[path.stem] = dataset.file_hash(dataset.inside(source, rel))
    dev_group, dev_hashes = defaultdict(list), {}
    for image_id, media in dev_media.items():
        digest = dataset.file_hash(media)
        dev_group[digest].append(image_id)
        dev_hashes[image_id] = digest
    if set(train_groups.values()) & dev_group.keys():
        raise ValueError("Training image bytes overlap the official validation images")
    assignments, scope = {}, set()
    for digest, image_ids in sorted(dev_group.items()):
        split = "test" if int(sha256(f"{SEED}:{digest}".encode()).hexdigest()[:8], 16) % 2 else "dev"
        assignments.update((value, split) for value in image_ids)
        scope.update(image_ids)
    dev = [row for row in dataset.read_manifest(source / "dev.jsonl") if assignments[group_id(row)] == "dev"]
    holdout = []
    for item in records(annotations):
        image_id = item["image_id"]
        if image_id not in scope or assignments[image_id] != "test":
            continue
        image = dev_media[image_id]
        holdout.append(dict(question_id=item["question_id"], image=str(image), image_id=image_id,
                            question=item["question"], image_sha256=dev_hashes[image_id]))
    if len({row["question_id"] for row in holdout}) != len(holdout) or not dev or not holdout:
        raise ValueError("Empty development or unknown/duplicate holdout questions")
    if len(train) != manifest["rows"]["train"]:
        raise ValueError("Train row count differs from original receipt")
    output = root / "dataset"
    output.mkdir(exist_ok=True)
    splits = {"train": train, "dev": dev, "test": holdout}
    names = {"train": "train.jsonl", "dev": "dev.jsonl", "test": "heldout-answerless.jsonl"}
    for split, name in names.items():
        dataset.write_rows(output / name, splits[split])
    receipt = dict(schema=1, model="minicpm", dataset_name="TextVQA 0.5.1 OCR",
                   manifest_sha256=file_hash(source / "data.json"), split_seed=SEED,
                   rows={s: len(value) for s, value in splits.items()},
                   groups=dict(train=len(set(train_groups.values())), dev=len(
                       {digest for digest, ids in dev_group.items() if assignments[ids[0]] == "dev"}),
                       test=len({digest for digest, ids in dev_group.items() if assignments[ids[0]] == "test"})),
                   output_sha256={split: file_hash(output / name) for split, name in names.items()},
                   outputs={split: f"dataset/{name}" for split, name in names.items()},
                   annotation_sha256=ASSETS["dev.json"][2],
                   holdout_scope="all official question IDs on held-out images admitted by the shared media build",
                   official_test_split=False)
    dataset.write(output / "receipt.json", receipt)
    return receipt


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "run", "annotations"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--code-sha256", required=True)
    parser.add_argument("--dataset-code-sha256", required=True)
    args = parser.parse_args()
    pins = ((args.source / "data.json", args.source_sha256), (Path(__file__), args.code_sha256),
            (Path(dataset.__file__), args.dataset_code_sha256))
    if any(dataset.file_hash(path) != digest for path, digest in pins):
        raise ValueError("TextVQA source or code bytes changed")
    from training_pipeline_contracts import need_shared_storage
    args.run.mkdir(parents=True, exist_ok=True)
    for path in (args.source, args.run, args.annotations):
        need_shared_storage(path.resolve(strict=True))
    print(json.dumps(prepared(args.source, args.run, args.annotations), ensure_ascii=False))


if __name__ == "__main__":
    main()
