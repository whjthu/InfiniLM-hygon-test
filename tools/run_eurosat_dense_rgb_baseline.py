"""Fit and compare RGB-only dense EuroSAT controls on frozen geographic dev blocks."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image


TARGETS = ("ndvi", "ndwi_green_nir", "ndbi")
SHAPE = (64, 64)
VERSION = "eurosat-dense-rgb-spectral-landcover-full-v1"
PIXEL_BINS = 2048
RIDGE = 0.001
PATCHES_PER_BLOCK = 2
SAMPLE_PIN = "eurosat-dense-rgb-ridge-dev-v1"


def checked(path, digest, size=None):
    raw = path.read_bytes()
    if (size is not None and len(raw) != size) or sha256(raw).hexdigest() != digest:
        raise ValueError(f"Pinned bytes differ for {path.name}")
    return raw


def load_rows(release, receipt):
    names = ("train.jsonl", "dev.jsonl", "assets.private.jsonl")
    checked_rows = {}
    for name in names:
        pinned = receipt["outputs"][name]
        if Path(pinned["path"]).resolve(strict=True) != release / name:
            raise ValueError(f"Unexpected manifest path for {name}")
        checked_rows[name] = checked(release / name, pinned["sha256"], pinned["bytes"])

    seen_ids = set()
    rows = {}
    for split in ("train", "dev"):
        ids = set()
        for row in map(json.loads, checked_rows[f"{split}.jsonl"].splitlines()):
            identity = row["id"]
            if identity in seen_ids:
                raise ValueError("Duplicate input identity in train/dev")
            seen_ids.add(identity)
            ids.add(identity)
            rows[identity] = (split, row)
        if len(ids) != receipt["counts"][split]["rows"]:
            raise ValueError(f"Unexpected {split} row denominator")

    grouped = {"train": defaultdict(list), "dev": defaultdict(list)}
    seen_blocks = {}
    seen_images = set()
    for asset in map(json.loads, checked_rows["assets.private.jsonl"].splitlines()):
        entry = rows.pop(asset["id"], None)
        if entry is None:
            if asset["split"] in grouped:
                raise ValueError("Duplicated or unmatched train/dev asset")
            continue
        split, row = entry
        block = tuple(asset["geographic_block"])
        image_sha = asset["original_rgb_sha256"]
        if len(block) != 2 or seen_blocks.setdefault(block, split) != split:
            raise ValueError("Geographic block crosses train and dev")
        if image_sha in seen_images:
            raise ValueError("RGB content repeats across the train/dev manifest")
        seen_images.add(image_sha)
        if (asset["split"] != split or row["images"] != [asset["image"]]
                or any(row[key] != asset[key] for key in
                       ("spectral_indices", "targets_sha256", "valid_pixels"))):
            raise ValueError("Train/dev asset and manifest disagree")
        grouped[split][block].append((row, image_sha))
    if rows or any(len(grouped[s]) != receipt["counts"][s]["groups"] for s in grouped):
        raise ValueError("Train/dev block coverage disagrees with the receipt")
    return grouped


def load_patch(release, row, image_sha, project):
    image_path = Path(row["images"][0]).resolve(strict=True)
    target_path = Path(row["spectral_indices"]).resolve(strict=True)
    if (not image_path.is_relative_to(project / "datasets")
            or not target_path.is_relative_to(release / "dense")):
        raise ValueError("Train/dev patch escapes the released project tree")
    with Image.open(BytesIO(checked(image_path, image_sha))) as image:
        if image.size != SHAPE or image.mode != "RGB":
            raise ValueError("RGB patch must have its original 64x64, three-channel format")
        pixels = np.asarray(image, dtype=np.float64).reshape(-1, 3) / 255.0

    with np.load(BytesIO(checked(target_path, row["targets_sha256"])), allow_pickle=False) as archive:
        if set(archive.files) != set(TARGETS) | {name + "_valid" for name in TARGETS}:
            raise ValueError("Unexpected measured target or validity mask keys")
        fields = []
        for name in TARGETS:
            values, mask = archive[name], archive[name + "_valid"]
            if (values.dtype != np.float32 or mask.dtype != np.bool_
                    or values.shape != SHAPE or mask.shape != SHAPE
                    or mask.sum() == 0 or mask.sum() != row["valid_pixels"][name]
                    or not np.isfinite(values[mask]).all() or (np.abs(values[mask]) > 1).any()):
                raise ValueError(f"Invalid measured values or pixel count for {name}")
            fields.append((values.ravel(), mask.ravel()))
    red, green, blue = pixels.T
    inputs = np.column_stack((np.ones(len(red)), red, green, blue, red**2, green**2, blue**2,
                              red * green, red * blue, green * blue))
    return inputs, fields


def patches(grouped):
    for block, records in sorted(grouped.items()):
        ordered = sorted(records, key=lambda pair:
                         sha256((SAMPLE_PIN + ":" + pair[0]["id"]).encode()).digest())
        for row, digest in ordered[:PATCHES_PER_BLOCK]:
            yield block, row, digest


def fit(project, release, selected):
    gram = np.zeros((len(TARGETS), 10, 10))
    rhs = np.zeros((len(TARGETS), 10))
    hist = np.zeros((len(TARGETS), PIXEL_BINS), dtype=np.int64)
    for _, row, digest in selected:
        inputs, fields = load_patch(release, row, digest, project)
        for column, (values, mask) in enumerate(fields):
            x, y = inputs[mask], values[mask].astype(np.float64)
            gram[column] += x.T @ x
            rhs[column] += x.T @ y
            bucket = np.clip(((y + 1.0) * (PIXEL_BINS / 2)).astype(np.int64), 0, PIXEL_BINS - 1)
            hist[column] += np.bincount(bucket, minlength=PIXEL_BINS)
    rows = hist.sum(axis=1)
    if (rows == 0).any():
        raise ValueError("Training has no measured pixels for an index")
    penalty = np.diag([0.0] + [RIDGE] * 9)
    weights = np.linalg.solve(gram + rows[:, None, None] * penalty, rhs[..., None])[..., 0]
    median_bins = [(np.cumsum(counts) >= (total + 1) // 2).argmax()
                   for counts, total in zip(hist, rows)]
    constants = (np.array(median_bins) + 0.5) * (2 / PIXEL_BINS) - 1
    return weights, constants, rows


def evaluate(project, release, selected, weights, constants):
    blocks = defaultdict(lambda: np.zeros((len(TARGETS), 3)))
    for block, row, digest in selected:
        inputs, fields = load_patch(release, row, digest, project)
        predictions = np.clip(inputs @ weights.T, -1, 1)
        for column, (values, mask) in enumerate(fields):
            y = values[mask]
            blocks[block][column] += (
                np.abs(y - constants[column]).sum(),
                np.abs(y - predictions[mask, column]).sum(),
                mask.sum(),
            )
    totals = np.asarray(list(blocks.values()))
    block_errors = totals[:, :, :2] / totals[:, :, 2:]
    macro = block_errors.mean(axis=0)
    micro = totals[:, :, :2].sum(axis=0) / totals[:, :, 2:].sum(axis=0)
    delta = block_errors[:, :, 1] - block_errors[:, :, 0]
    groups = len(totals)
    draw = np.random.default_rng(20261204).integers(groups, size=(4000, groups))
    lower, upper = np.quantile(delta[draw].mean(axis=1), [0.025, 0.975], axis=0)
    return {
        name: {
            "scored_valid_pixels": int(totals[:, i, 2].sum()),
            "pixel_mae": {"train_median": micro[i, 0], "ridge": micro[i, 1]},
            "geographic_macro_mae": {"train_median": macro[i, 0], "ridge": macro[i, 1]},
            "ridge_minus_median_macro_mae_95pc_block_bootstrap": [lower[i], upper[i]],
            "geographic_blocks_improved": int((delta[:, i] < 0).sum()),
        }
        for i, name in enumerate(TARGETS)
    }


def run(project, receipt_sha):
    start = time.monotonic()
    release = project / "datasets" / "multimodal-releases" / VERSION
    receipt = json.loads(checked(release / "receipt.json", receipt_sha))
    if receipt["version_id"] != VERSION:
        raise ValueError("Wrong EuroSAT dense release")
    grouped = load_rows(release, receipt)
    train, dev = (list(patches(grouped[split])) for split in ("train", "dev"))
    weights, constants, valid_train_pixels = fit(project, release, train)
    metrics = evaluate(project, release, dev, weights, constants)
    return {
        "version": VERSION,
        "receipt_sha256": receipt_sha,
        "scope": "RGB-only control fitted on train, evaluated on geographic dev blocks",
        "release_formal_training_authorized": receipt["formal_training_authorized"],
        "released_denominators": receipt["counts"],
        "evaluated_patches_per_block_at_most": PATCHES_PER_BLOCK,
        "sampling": SAMPLE_PIN,
        "train_rows": len(train),
        "train_geographic_blocks": len(grouped["train"]),
        "dev_rows": len(dev),
        "dev_geographic_blocks": len(grouped["dev"]),
        "ridge_penalty_per_training_pixel": RIDGE,
        "train_valid_pixels": dict(zip(TARGETS, valid_train_pixels.tolist())),
        "train_median_histogram_bin_width": 2 / PIXEL_BINS,
        "train_median_constants": dict(zip(TARGETS, constants.tolist())),
        "dev_metrics": metrics,
        "blind_gold_reads": 0,
        "blind_metric_rows": 0,
        "elapsed_seconds": time.monotonic() - start,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    result = run(args.project.resolve(strict=True), args.receipt_sha256)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
