"""Materialize train/dev spectral-index supervision for the existing Qwen Swift entry."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_qwen_eurosat_rgb import digest, require_pinned, write


SCHEMA = "qwen-eurosat-rgb-spectral-quantiles-v1"
INDICES = ("ndvi", "ndwi_green_nir")
PROMPT = ("<image>\nEstimate the 10th, 50th and 90th percentiles of NDVI and green–NIR NDWI "
          "over this RGB satellite patch. Reply with one JSON object with exactly two keys, "
          "ndvi and ndwi_green_nir, each containing three numbers in percentile order. "
          "Every value must be between -1 and 1.")


def values(row):
    result = []
    for key in INDICES:
        seq = row[key]
        if not isinstance(seq, list) or len(seq) != 3 or any(
                type(v) not in (float, int) or not math.isfinite(v) or not -1 <= v <= 1 for v in seq):
            raise ValueError("Invalid spectral quantile range or format")
        if sorted(seq) != seq:
            raise ValueError("Inverted percentile order")
        result.append(seq)
    return result


def messages(row):
    target = {name: [round(value, 4) for value in quantiles]
              for name, quantiles in zip(INDICES, values(row), strict=True)}
    return [{"role": "user", "content": PROMPT},
            {"role": "assistant", "content": json.dumps(target, separators=(",", ":"), allow_nan=False)}]


def prepare(project, claim):
    release = project / claim["release"]
    receipt = json.loads(require_pinned(release / "receipt.json", claim["release_sha256"]).read_bytes())
    base = project / claim["base_data"]
    base_manifest = require_pinned(base / "data/data.json", claim["base_data_sha256"])
    if json.loads(base_manifest.read_bytes())["rows"] != {s: receipt["counts"][s]["rows"] for s in ("train", "dev")}:
        raise ValueError("The shared RGB carrier has a different supervised denominator")
    images = (base / "data/images").resolve(strict=True)
    output = project / claim["data_output"]
    if output.exists() or not images.is_relative_to(project) or not output.parent.is_relative_to(project):
        raise ValueError("Expected fresh output next to the same original shared RGB files")
    assets = {}
    asset_file = require_pinned(release / "assets.private.jsonl", receipt["outputs"]["assets.private.jsonl"]["sha256"])
    with asset_file.open(encoding="utf-8") as stream:
        for line in stream:
            asset = json.loads(line)
            if asset["id"] in assets:
                raise ValueError("Repeated spectral asset ID")
            assets[asset["id"]] = asset
    unique_images, group_splits, pin_rows, training_constants = set(), {}, {}, [list() for _ in range(6)]
    with TemporaryDirectory(prefix=".eurosat-quantile-data-", dir=output.parent) as work:
        pending = Path(work) / "pending"
        data = pending / "data"
        data.mkdir(parents=True)
        (data / "images").symlink_to(images, target_is_directory=True)
        by_split = {}
        for split in ("train", "dev"):
            manifest = require_pinned(release / f"{split}.jsonl", receipt["outputs"][f"{split}.jsonl"]["sha256"])
            target = data / manifest.name
            group_ids = set()
            count = 0
            with manifest.open(encoding="utf-8") as src, target.open("x", encoding="utf-8", newline="\n") as sink:
                for line in src:
                    row = json.loads(line)
                    asset = assets.pop(row["id"])
                    if (asset["split"] != split or row["task"] != "estimate_optical_surface_index_quantiles"
                            or row["quantiles"] != [0.1, 0.5, 0.9]
                            or group_splits.setdefault(asset["group"], split) != split):
                        raise ValueError("Unexpected task or geographic leakage across train and dev")
                    group_ids.add(asset["group"])
                    original, = row["images"]
                    original = Path(original).resolve(strict=True)
                    pin = asset["rgb_sha256"]
                    candidate = images / (pin[:16] + ".jpg")
                    if pin in unique_images or not original.is_relative_to(project / "datasets"):
                        raise ValueError("Repeated image or original RGB path outside shared dataset storage")
                    if not original.samefile(candidate):
                        require_pinned(original, pin)
                    require_pinned(candidate, pin)
                    unique_images.add(pin)
                    if split == "train":
                        for column, value in zip(training_constants, (v for seq in values(row) for v in seq), strict=True):
                            column.append(value)
                    sink.write(json.dumps(dict(id=row["id"], images=[str(candidate)], messages=messages(row)),
                                          ensure_ascii=False, separators=(",", ":")) + "\n")
                    count += 1
            by_split[split] = dict(rows=count, groups=len(group_ids))
            if by_split[split] != receipt["counts"][split]:
                raise ValueError("Supervised row or geographic group denominator differs from publisher")
            pin_rows[split] = digest(target)
        from statistics import median

        for asset in assets.values():
            if asset["split"] != "test" or asset["group"] in group_splits or asset["rgb_sha256"] in unique_images:
                raise ValueError("Blind asset overlaps the supervised scope")
        if len(assets) != receipt["counts"]["test"]["rows"]:
            raise ValueError("Blind metadata denominator differs from publisher")
        train_control = [median(col) for col in training_constants]
        manifest = data / "data.json"
        counts = {s: v["rows"] for s, v in by_split.items()}
        write(manifest, dict(schema=1, contract=SCHEMA, rows=counts, jsonl_sha256=pin_rows,
                             unique_images=len(unique_images), geographic_counts=by_split,
                             source_release=claim["release"], release_sha256=claim["release_sha256"],
                             source_scope="train and development RGB with measured-index targets", blind_target_reads=0))
        write(pending / "dataset-contract.json", dict(data_manifest_sha256=digest(manifest),
                                                      data_manifest_contract=SCHEMA, display=claim["display"]))
        result = dict(data_manifest_sha256=digest(manifest), dataset_contract_sha256=digest(pending/"dataset-contract.json"),
                      geographic_counts=by_split, blind_rows=receipt["counts"]["test"]["rows"], blind_target_reads=0,
                      checked_unique_rgb=len(unique_images), training_median_control=train_control,
                      publisher_formal_training_authorized=receipt["formal_training_authorized"])
        write(pending/"prepare-receipt.json", result)
        pending.rename(output)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("claim", type=Path)
    parser.add_argument("--claim-sha256", required=True)
    args = parser.parse_args()
    frozen = json.loads(require_pinned(args.claim, args.claim_sha256).read_bytes())
    print(json.dumps(prepare(args.project.resolve(strict=True), frozen), sort_keys=True))


if __name__ == "__main__":
    main()
