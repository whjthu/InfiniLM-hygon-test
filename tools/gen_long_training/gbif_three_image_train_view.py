"""Publish only the authorized train/dev GBIF three-photo inputs on shared storage."""

from argparse import ArgumentParser
from collections import Counter
from errno import EXDEV
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import json
import os

from gbif_three_image_choice import RETRIEVAL_RECEIPT, SOURCE_RECEIPT, digest, input_row, pinned


ASSET_MANIFEST = "6cd05e8328baa4d4e38bf614ce8664079279206a21570844a344d1c3f133b2e3"
SAMPLER = "c25b5f6b04d14eda9def47571af3c00cec2d987015ea6ae596b1d088989fd269"
OUTPUT = "results/minicpm-gbif-three-image-train-dev-v1"
FAMILY = "minicpm-gbif-near-species-retrieval-768-v1"


def supplier(path):
    verified = pinned(path, SAMPLER)
    spec = spec_from_file_location("frozen_gbif_sampler", verified)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_train_dev(project, assets):
    result, authorized_groups, creators, observations = {}, {}, {}, {}
    crawler = (project / "datasets/domain-public-crawler-v1").resolve(strict=True)
    with pinned(assets, ASSET_MANIFEST).open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            split = row["split"]
            if split not in {"train", "dev"}:
                continue
            ident = row["id"]
            source = Path(row["image"]).resolve(strict=True)
            owners = {value.strip().casefold() for value in row["creators"] if value.strip()}
            if (ident != row["sha256"] or ident in result or not owners or not source.is_relative_to(crawler)
                    or not row["sources"] or authorized_groups.setdefault(row["group"], split) != split
                    or any(creators.setdefault(owner, split) != split for owner in owners)):
                raise ValueError("Train/dev media identity, creator or observation isolation differs")
            for member in row["sources"]:
                license_pair = member["license"]["code"], member["license"]["version"]
                if (member["provider"] != "gbif" or license_pair not in {("by", "4.0"), ("cc0", "1.0")}
                        or (license_pair[0] == "by" and not member["creator"])
                        or not member["source_url"].startswith("https://www.gbif.org/occurrence/")
                        or observations.setdefault(member["source_url"].rstrip("/"), split) != split):
                    raise ValueError("Original GBIF attribution, permission or observation identity differs")
            result[ident] = dict(row, image=str(source), owner_set=owners, genus=row["label"].split()[0])
    return result


def copy_media(pinned_assets, media):
    from PIL import Image

    extensions = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
    for ident in sorted(pinned_assets):
        row = pinned_assets[ident]
        original = pinned(Path(row["image"]), ident)
        with Image.open(original) as image:
            if image.format not in extensions or not 0 < image.width * image.height <= 8192**2:
                raise ValueError("Unexpected original image format or size")
            ext = extensions[image.format]
            image.verify()
        destination = media / (ident + ext)
        try:
            os.link(original, destination)
        except OSError as exc:
            if exc.errno != EXDEV:
                raise
            with destination.open("xb"):
                pass
            copyfile(original, destination)
        pinned(destination, ident)
        yield original, destination.name, ident


def accepted_preparation(project, path, sha):
    binding = json.loads(pinned(path, sha).read_bytes())
    expected = {"decision": "allow_internal_train_dev_preparation", "task_family": FAMILY,
                "source_receipt_sha256": SOURCE_RECEIPT, "evaluation_receipt_sha256": RETRIEVAL_RECEIPT,
                "output": OUTPUT, "blind_artifacts": False}
    if any(binding.get(key) != value for key, value in expected.items()) or not binding.get("approved_by"):
        raise ValueError("Expected a specific internal train/dev data usage decision")
    output = project / OUTPUT
    if output.exists() or output.is_symlink() or output.parent.resolve(strict=True) != project / "results":
        raise ValueError("Use the original frozen new shared output only")
    return output


def prepare(project, approval, approval_sha, supplier_path):
    approved = accepted_preparation(project, approval, approval_sha)
    mod = supplier(supplier_path)
    source, source_receipt = mod.release(project, mod.SOURCE, SOURCE_RECEIPT)
    eval_home, eval_receipt = mod.release(project, mod.EVALUATION, RETRIEVAL_RECEIPT)
    if (source_receipt["outputs"]["assets"]["sha256"] != ASSET_MANIFEST
            or eval_receipt["receipt_sha256"] != SOURCE_RECEIPT):
        raise ValueError("Dataset versions and original photo provenance differ")
    photos = load_train_dev(project, source / "assets.jsonl")
    observed = Counter(photo["split"] for photo in photos.values())
    if observed != {name: source_receipt["counts"][name]["rows"] for name in ("train", "dev")}:
        raise ValueError("Source train/dev metadata denominator differs")
    train, train_groups, train_ids = mod.draw_train(photos)
    dev, dev_groups, dev_ids = mod.evaluation(eval_home, eval_receipt, photos, "dev")
    if (len(train) != 4808 or len(train_groups) != 257 or len(train_ids) != 1202
            or Counter(row["messages"][1]["content"] for row in train) != {"A": 2404, "B": 2404}
            or (len(dev), len(set(dev_groups.values()))) != (200, 39) or train_ids & dev_ids):
        raise ValueError("Derived assets disagree with the actual pinned metadata observation")
    with TemporaryDirectory(dir=approved.parent, prefix=".gbif-three-image-") as tmp:
        output = Path(tmp) / "bundle"
        dataset = output / "dataset"
        media = dataset / "media"
        media.mkdir(parents=True)
        # Use only the train and dev source membership; no original or derived test path is mounted.
        remap = {}
        for original, name, ident in copy_media({key: photos[key] for key in train_ids | dev_ids}, media):
            remap[str(original)] = (str(approved / "dataset/media" / name), ident)
        for name, examples in (("train", train), ("dev", dev)):
            def mapped_rows():
                for row in examples:
                    input_row(row, supervised=True)
                    yield dict(row, images=[remap[path][0] for path in row["images"]])
            mod.write_rows(dataset / f"{name}.jsonl", mapped_rows())
        mod.write_rows(dataset / "asset-sha256.jsonl", (
            {"media": relative, "sha256": pin} for relative, pin in sorted(remap.values())))
        result = {
            "model": "minicpm", "dataset_name": "GBIF 同属近种三图匹配", "family": FAMILY,
            "approval_sha256": approval_sha, "source_receipt_sha256": SOURCE_RECEIPT,
            "evaluation_receipt_sha256": RETRIEVAL_RECEIPT, "source_assets_manifest_sha256": ASSET_MANIFEST,
            "rows": {"train": len(train), "dev": len(dev), "test": 0},
            "groups": {"train": len(train_groups), "dev": len(set(dev_groups.values())), "test": 0},
            "outputs": {name: f"dataset/{name}.jsonl" for name in ("train", "dev")},
            "output_sha256": {name: digest(dataset / f"{name}.jsonl") for name in ("train", "dev")},
            "media_manifest_sha256": digest(dataset / "asset-sha256.jsonl"), "images_pinned": len(remap),
            "blind_media_written": False, "blind_key_opened": False, "formal_training_authorized": False,
        }
        mod.json_write(dataset / "receipt.json", result)
        output.rename(approved)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "approval", "sampler"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--approval-sha", required=True)
    args = parser.parse_args()
    result = prepare(args.project.resolve(strict=True), args.approval, args.approval_sha, args.sampler)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
