"""Independently verify ART-02 training views and freeze a prompt-only blind roster."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from art02_geometry import PLANS, judge
from data import digest, identity, rows, write


def freeze(public, private, csv_root, native, expected_result, output, *, plans=PLANS):
    if digest(native) != expected_result or output.exists() or output.is_symlink():
        raise ValueError("Expected the original completed native result and a unique output directory")
    originals = json.loads(native.read_bytes())
    manifest_path = public / "manifest.jsonl"
    original_pin = digest(manifest_path)
    if (original_pin != originals["builder"]["manifest_sha256"]
            or digest(csv_root / "receipt.json") != originals["csv_receipt_sha256"]):
        raise ValueError("The original image manifest or actual CSV release has changed")
    manifest = rows(manifest_path)
    expected = sum(n for n, _ in plans.values())
    if (len(manifest) != expected or len({r["id"] for r in manifest}) != expected
            or len({r["sha256"] for r in manifest}) != expected or {row["split"] for row in manifest} != plans.keys()):
        raise ValueError("The full manifest count, deduplication or split names differ")
    key_file = private / "test.gold.jsonl"
    key_sha = digest(key_file)
    if key_sha != originals["builder"]["splits"]["test"]["gold_sha256"]:
        raise ValueError("The private gold file has changed")
    gold = {item["id"]: item for item in rows(key_file)}
    group_totals = set()
    acquired = {}
    for split, (count, group_count) in plans.items():
        current = [row for row in manifest if row["split"] == split]
        groups = {row["group"] for row in current}
        if (len(current) != count or len(groups) != group_count or group_totals & groups
                or digest(csv_root / f"{split}.csv") != originals["csv"]["splits"][split]["sha256"]):
            raise ValueError(f"Invalid or overlapping {split} split")
        group_totals.update(groups)
        with (csv_root / f"{split}.csv").open(encoding="utf-8", newline="") as f:
            table = list(csv.DictReader(f))
        if not all(observed == {"image": row["file"], "prompt": row["caption"]}
                   for observed,row in zip(table,current,strict=True)):
            raise ValueError(f"DiffSynth CSV no longer matches the source rows for {split}")
        selected = sorted(current, key=lambda row: identity(["art02-independent-media-probe", row["id"]]))[:8]
        for row in selected:
            image_path = public / row["file"]
            if digest(image_path) != row["sha256"] or (
                    split == "test" and not judge(image_path, gold[row["id"]])["color_and_position_exact"]):
                raise ValueError(f"Independent image byte or geometry check failed: {row['id']}")
        acquired[split] = {"rows": count, "families": group_count, "independent_media_readback": len(selected)}
    test = [row for row in manifest if row["split"] == "test"]
    if ({r["id"]: r["group"] for r in test} != {k: v["group"] for k, v in gold.items()}
            or set(item["split"] for item in gold.values()) != {"test"}):
        raise ValueError("Independent gold roster does not match the public testing cohort")
    ids = [
        {"id": row["id"], "prompt": row["caption"], "seed": int(identity(["art02-blind-noise-v1", row["id"]])[:15],16)}
        for row in test
    ]
    if len({item["seed"] for item in ids}) != len(ids):
        raise ValueError("Two test cases unexpectedly share the same noise seed")
    with TemporaryDirectory(dir=output.parent, prefix=".art02-blind-") as folder:
        stage = Path(folder) / "release"
        stage.mkdir()
        prompt_file = stage / "prompts.jsonl"
        with prompt_file.open("x",encoding="utf-8",newline="\n") as f:
            for row in ids:
                f.write(json.dumps(row, sort_keys=True)+"\n")
        receipt = {
            "schema": 1, "original_native_step": originals["step"], "native_result_sha256": expected_result,
            "source_manifest_sha256": original_pin, "csv_receipt_sha256": originals["csv_receipt_sha256"],
            "splits": acquired, "prompt_sha256": digest(prompt_file), "private_gold_sha256": key_sha,
            "prediction_fields": ["id", "prompt", "seed"], "frozen_actual_bf16_noise": False,
            "prediction_count": 0, "width": 512, "height": 512,
        }
        write(stage / "receipt.json", receipt)
        stage.rename(output)
    return receipt


def main():
    m = ArgumentParser(description=__doc__)
    for name in ("public", "private", "csv", "native_result", "output"):
        m.add_argument(name, type=Path)
    m.add_argument("--native-result-sha", required=True)
    a = m.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from training_pipeline_contracts import need_shared_storage
    need_shared_storage(a.output.parent.resolve(strict=True))
    result = freeze(a.public,a.private,a.csv,a.native_result,a.native_result_sha,a.output)
    print(json.dumps(result,sort_keys=True))


if __name__ == "__main__":
    main()
