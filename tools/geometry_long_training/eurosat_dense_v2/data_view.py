"""Seal an RGB-only EuroSAT training view without blind or multispectral files."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

import alignment
import dense


RELEASE_SHA = "340aa446e461d7bc1f6d5309944f418dca7b7d1307eebdef63a0ef369417f076"
CONTROL_SHA = "5f21ed86798d6d512ee8e9964b4bede012331a4044e4730aa9351ec85584b69d"
CONTROL_TRAIN_ROWS = 1248
OFFICIAL = {"train": {"rows": 16774, "groups": 662}, "dev": {"rows": 3069, "groups": 108},
            "test": {"rows": 2426, "groups": 104}}
PREPARED_SCHEMA = "codebench.eurosat-dense-supervised-view/v1"


def sha(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pin(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Unexpected frozen bytes: {path.name}")
    return path


def read(path):
    return json.loads(path.read_bytes())


def load_control(path):
    return dense.load_control(pin(path, CONTROL_SHA))


def release(control, project):
    root, original = dense.read_release(control, project, RELEASE_SHA)
    if original["counts"] != OFFICIAL:
        raise ValueError("Unexpected original geographic partitions")
    return root, original


def alignment_gate(report):
    records = report["patches"]
    zero_equivalent = sum(row["gain_from_shift"] <= 0.015 for row in records)
    fraction = zero_equivalent / len(records)
    median = float(np.median([row["unshifted_rgb_correlation"] for row in records]))
    return {"development_alignment_pass": bool(fraction >= 0.90 and median >= 0.75),
            "zero_or_nearly_equal_count": zero_equivalent, "fraction": fraction,
            "unshifted_rgb_median": median, "criteria": {"zero_or_nearly_equal_fraction": 0.90,
                  "near_equal_shift_gain": 0.015, "unshifted_rgb_median": 0.75}}


def audit_alignment(control, project, root, original):
    result = alignment.check(control, project, root, original, rows=64)
    if result["rows"] != 64 or result["independent_groups"] != 64:
        raise ValueError("Alignment audit must use 64 fixed development blocks")
    return {**result, **alignment_gate(result), "release_sha256": RELEASE_SHA,
            "heldout_gold_read": False, "reference_native_visible_bands": ["B04", "B03", "B02"]}


def stage_file(source, target, expected):
    pin(source, expected)
    if target.exists():
        pin(target, expected)
        return 0
    try:
        os.link(source, target, follow_symlinks=False)
        return 1
    except OSError:
        with source.open("rb") as inp, target.open("xb") as out:
            shutil.copyfileobj(inp, out)
        pin(target, expected)
        return 0


def write_lines(path, rows):
    with path.open("x", encoding="utf8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")


def make_view(project, root, original, control, proof, proof_sha, destination):
    report = read(pin(proof, proof_sha))
    if (report["release_sha256"] != RELEASE_SHA or report["independent_groups"] != 64
            or report["rows"] != 64 or not alignment_gate(report)["development_alignment_pass"]):
        raise ValueError("The native visible bands and RGB coordinate audit did not pass")
    if (not destination.is_relative_to(project / "datasets") or destination == project / "datasets"
            or destination.exists() or not destination.parent.is_dir()):
        raise ValueError("Choose a fresh directory on shared datasets storage")
    groups = control.load_rows(root, original)
    original_rows = list(control.patches(groups["train"]))
    if len(original_rows) != CONTROL_TRAIN_ROWS:
        raise ValueError("The CPU control's frozen train sample differs")
    coefficients, medians, pixels = control.fit(project, root, original_rows)
    linked = 0
    with TemporaryDirectory(dir=destination.parent, prefix=".eurosat-dense-") as tmp:
        stage = Path(tmp) / "view"
        for kind in ("rgb", "dense"):
            (stage / kind).mkdir(mode=0o700, parents=True)
        new_assets, paths = [], {}
        for split in ("train", "dev"):
            new_rows = []
            for group, rows in sorted(groups[split].items()):
                for row, image_sha in rows:
                    image = Path(row["images"][0]).resolve(strict=True)
                    target = Path(row["spectral_indices"]).resolve(strict=True)
                    if not image.is_relative_to(project / "datasets") or not target.is_relative_to(root / "dense"):
                        raise ValueError("Original supervised input leaves its release")
                    image_name, target_name = image_sha + ".jpg", row["targets_sha256"] + ".npz"
                    linked += stage_file(image, stage / "rgb" / image_name, image_sha)
                    linked += stage_file(target, stage / "dense" / target_name, row["targets_sha256"])
                    mapped = {"id": row["id"], "images": [str(destination / "rgb" / image_name)],
                              "spectral_indices": str(destination / "dense" / target_name),
                              "targets_sha256": row["targets_sha256"], "valid_pixels": row["valid_pixels"]}
                    new_rows.append(mapped)
                    new_assets.append({**mapped, "split": split, "image": mapped["images"][0], "geographic_block": group,
                                       "original_rgb_sha256": image_sha})
            file = stage / (split + ".jsonl")
            write_lines(file, new_rows)
            paths[file.name] = {"sha256": sha(file), "path": str(destination / file.name), "bytes": file.stat().st_size}
        compact = stage / "assets.private.jsonl"
        write_lines(compact, new_assets)
        paths[compact.name] = {"sha256": sha(compact), "path": str(destination / compact.name),
                               "bytes": compact.stat().st_size}
        ridge = stage / "ridge.json"
        dense.write_json(ridge, {"coefficients": coefficients.tolist(), "train_medians": medians.tolist(),
                                  "train_valid_pixels": pixels.tolist(), "train_rows": len(original_rows),
                                  "sampling": control.SAMPLE_PIN, "original_development_step": "1103606.7521"})
        wrapped = {"schema": PREPARED_SCHEMA, "version_id": control.VERSION, "counts": OFFICIAL,
                   "source_receipt_sha256": RELEASE_SHA, "source_train_manifest_sha256": original["outputs"]["train.jsonl"]["sha256"],
                   "formal_training_authorized": original["formal_training_authorized"], "alignment_sha256": proof_sha,
                   "outputs": paths, "hard_links_created": linked, "ridge_sha256": sha(ridge),
                   "source_asset_index_read": True, "blind_prompt_files_opened": False, "blind_targets_opened": False,
                   "supervised_media_only": True}
        dense.write_json(stage / "receipt.json", wrapped)
        stage.rename(destination)
    return wrapped


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    mode = parser.add_subparsers(dest="mode", required=True)
    audit = mode.add_parser("alignment")
    audit.add_argument("--output", type=Path, required=True)
    stage = mode.add_parser("seal")
    stage.add_argument("--output", type=Path, required=True)
    stage.add_argument("--alignment", type=Path, required=True)
    stage.add_argument("--alignment-sha", required=True)
    args = parser.parse_args()
    project, output = args.project.resolve(strict=True), args.output.resolve()
    if output == project or not output.is_relative_to(project):
        raise ValueError("New artifacts must remain on project shared storage")
    control = load_control(args.control)
    root, original = release(control, project)
    if args.mode == "alignment":
        report = audit_alignment(control, project, root, original)
        dense.write_json(output, report)
        print(json.dumps({"sha256": sha(output), "alignment_pass": report["development_alignment_pass"], "rows": report["rows"]}))
    else:
        wrapped = make_view(project, root, original, control, args.alignment, args.alignment_sha, output)
        print(json.dumps({"receipt_sha256": sha(output / "receipt.json"), "counts": wrapped["counts"], "ridge_sha256": wrapped["ridge_sha256"]}))


if __name__ == "__main__":
    main()
