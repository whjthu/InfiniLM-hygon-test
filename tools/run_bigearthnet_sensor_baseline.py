"""Run a fixed BigEarthNet optical/radar baseline on the published native rasters."""

from argparse import ArgumentParser
from pathlib import Path
import json
import tempfile

from prepare_vlm_two_task_mix import digest, jsonl, pinned


BANDS = {
    "optical": ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"),
    "radar": ("VH", "VV"),
}


def features(media, expected, np, image):
    if digest(media) != expected:
        raise ValueError("Native raster SHA-256 changed")
    with image.open(media, formats=("TIFF",)) as source:
        data = np.asarray(source, dtype=np.float64)
    if (data.ndim != 2 or data.shape[0] != data.shape[1] or data.shape[0] not in {20, 60, 120}
            or not np.isfinite(data).all()):
        raise ValueError("Invalid or nonfinite native band")
    return [float(data.mean()), float(data.std()), *np.quantile(data, [0.1, 0.5, 0.9]).tolist()]


def load(project, spec, np, image):
    release = (project / spec["release"]).resolve(strict=True)
    if not release.is_relative_to(project):
        raise ValueError("Expected a shared release path")
    receipt = json.loads(pinned(release, "receipt.json", spec["receipt_sha256"]).read_bytes())
    metadata = pinned(release, "assets.private.jsonl", receipt["outputs"]["assets.private.jsonl"]["sha256"])
    evidence = {row["id"]: row for row in jsonl(metadata)}
    groups, boxes, ids, splits = {}, {}, set(), {}
    for split in ("train", "dev", "test"):
        name = f"{split}.jsonl"
        manifest = pinned(release, name, receipt["outputs"][name]["sha256"])
        members = []
        for row in jsonl(manifest):
            ident, group = row["id"], row["spatial_group"]
            registered = evidence[ident]
            box = registered["footprint_wgs84"]
            if (ident in ids or row["split"] != split or registered["split"] != split
                    or registered["spatial_group"] != group or groups.setdefault(group, split) != split
                    or len(box) != 4 or not all(np.isfinite(box)) or box[0] >= box[2] or box[1] >= box[3]):
                raise ValueError("Invalid image, spatial group or footprint in the frozen cohort")
            ids.add(ident)
            boxes[ident] = (split, box)
            if split == "test" and ({"labels", "reference_map"} & row.keys()):
                raise ValueError("Blind input contains targets")
            values = []
            for sensor, bands in BANDS.items():
                if set(row[sensor]) != set(bands):
                    raise ValueError("Native sensor channels differ from the contract")
                for band in bands:
                    descriptor = registered["rasters"][sensor][band]
                    media = pinned(release, row[sensor][band])
                    if str(media) != descriptor["path"]:
                        raise ValueError("Band path differs from the exposure receipt")
                    values.extend(features(media, descriptor["sha256"], np, image))
            labels = row["labels"] if split != "test" else None
            if labels is not None and (not isinstance(labels, list) or not labels
                    or not all(isinstance(label, str) and label.strip() for label in labels)):
                raise ValueError("Invalid multi-label target")
            members.append((ident, group, values, labels))
        expected = receipt["counts"][split]
        if len(members) != expected["rows"] or len({item[1] for item in members}) != expected["groups"]:
            raise ValueError("Frozen geographic cohort counts differ")
        splits[split] = members
    for a, (phase, x) in boxes.items():
        for b, (other, y) in boxes.items():
            if a < b and phase != other and min(x[2], y[2]) > max(x[0], y[0]) and min(x[3], y[3]) > max(x[1], y[1]):
                raise ValueError("Geographic footprints cross cohort boundaries")
    return splits


def compare(splits, wavelengths, ridge, np):
    columns = {"optical": 5 * wavelengths, "optical_radar": 5 * (wavelengths + len(BANDS["radar"]))}
    taxonomy = sorted({label for row in splits["train"] for label in row[3]})
    ids = {label: index for index, label in enumerate(taxonomy)}

    def labels(rows):
        result = np.zeros((len(rows), len(taxonomy)))
        for row_index, row in enumerate(rows):
            for label in row[3]:
                if label in ids:
                    result[row_index, ids[label]] = 1
        return result

    y_train, truth = labels(splits["train"]), labels(splits["dev"])
    absent = sorted({name for item in splits["dev"] for name in item[3]} - set(ids))
    outputs, results = {}, {}
    for key, stop in columns.items():
        raw = {split: np.array([row[2][:stop] for row in rows]) for split, rows in splits.items()}
        mean = raw["train"].mean(axis=0)
        std = raw["train"].std(axis=0)
        std[std == 0] = 1
        normalize = {split: (matrix - mean) / std for split, matrix in raw.items()}
        x = normalize["train"]
        bias = y_train.mean(axis=0)
        weights = np.linalg.solve(x.T @ x + ridge * np.eye(stop), x.T @ (y_train - bias))
        dev = normalize["dev"] @ weights + bias >= 0.5
        tp = (dev & (truth == 1)).sum(axis=0); fp = (dev & (truth == 0)).sum(axis=0)
        fn = (~dev & (truth == 1)).sum(axis=0)
        per = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
        scoreable = truth.sum(axis=0) > 0
        numerator = per[scoreable].sum()
        denominator = int(scoreable.sum()) + len(absent)
        results[key] = dict(dev_macro_f1=float(numerator / denominator), scored_classes=denominator,
                            unseen_dev_classes=len(absent), feature_columns=stop)
        predictions = normalize["test"] @ weights + bias
        outputs[key] = [dict(id=row[0], scores=dict(zip(taxonomy, score.tolist())))
                        for row, score in zip(splits["test"], predictions)]
    return results, outputs


def run(project, spec, output):
    import numpy as np
    from PIL import Image

    if output.exists() or not output.is_relative_to(project):
        raise ValueError("Expect a new output inside the shared project")
    splits = load(project, spec, np, Image)
    results, predictions = compare(splits, len(BANDS["optical"]), spec["ridge_strength"], np)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".bigearth-baseline-") as directory:
        stage = Path(directory) / "baseline"
        stage.mkdir()
        file_pins = {}
        for arm, rows in predictions.items():
            destination = stage / f"blind-{arm}.jsonl"
            with destination.open("x", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
            file_pins[arm] = digest(destination)
        result = dict(schema=1, input_sha256=spec["receipt_sha256"], arms=results,
                      counts={key: len(value) for key, value in splits.items()}, prediction_sha256=file_pins,
                      blind_scored=False, device="CPU", fitted_transform="training rows only", threshold=0.5)
        (stage / "result.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    spec = json.loads(pinned(project, args.plan, args.plan_sha256).read_bytes())
    print(json.dumps(run(project, spec, (project / spec["output"]).resolve()), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
