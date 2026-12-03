"""Compare JPEG RGB structure with its independently pinned Sentinel-2 RGB bands."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from dense import load_control, manifest, read_release, write_json


def shift_correlations(rgb, reference):
    if rgb.shape != (64, 64, 3) or reference.shape != rgb.shape:
        raise ValueError("Both inputs must use the original 64x64 RGB grid")
    visible = rgb[2:-2, 2:-2].reshape(-1, 3).astype(np.float64)
    scores = []
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            bands = reference[2 + dy:62 + dy, 2 + dx:62 + dx].reshape(-1, 3)
            correlations = []
            for channel in range(3):
                raster = bands[:, channel]
                enough = np.isfinite(raster) & (raster > 0)
                if enough.sum() < 2048:
                    continue
                left, right = visible[enough, channel], raster[enough]
                if min(left.std(), right.std()) > 0:
                    correlations.append(float(np.corrcoef(left, right)[0, 1]))
            if len(correlations) != 3:
                raise ValueError("Not enough informative pixels in all three visible channels")
            scores.append((float(np.mean(correlations)), dy, dx))
    return scores


def check(control, project, release, receipt, rows):
    import tifffile

    groups = control.load_rows(release, receipt)
    dev = groups["dev"]
    blocks = sorted(dev, key=lambda block: sha256(repr(block).encode()).digest())[:rows]
    selected = [next(control.patches({block: dev[block]})) for block in blocks]
    identities = {row["id"] for _, row, _ in selected}
    assets = {row["id"]: row for row in manifest(control, release, receipt, "assets.private.jsonl")
              if row["id"] in identities and row["split"] == "dev"}
    output = []
    for block, row, pin in selected:
        asset = assets[row["id"]]
        original = Path(row["images"][0]).resolve(strict=True)
        raster = Path(asset["native_multispectral"]).resolve(strict=True)
        if any(not path.is_relative_to(project / "datasets") for path in (original, raster)):
            raise ValueError("A paired raster path escapes the project datasets")
        with Image.open(BytesIO(control.checked(original, pin))) as image:
            jpeg = np.asarray(image)
        with tifffile.TiffFile(BytesIO(control.checked(raster, asset["native_multispectral_sha256"]))) as image:
            raw = image.asarray()
            tag = image.pages[0].tags.get(42113)
            nodata = float(tag.value) if tag is not None else None
        if raw.shape == (13, 64, 64):
            raw = np.moveaxis(raw, 0, -1)
        if raw.shape != (64, 64, 13) or raw.dtype != np.uint16:
            raise ValueError("Unexpected official 13-band tensor")
        visible_raster = raw[:, :, [3, 2, 1]].astype(np.float64)
        if nodata is not None:
            visible_raster[visible_raster == nodata] = np.nan
        scores = shift_correlations(jpeg, visible_raster)
        best = max(scores, key=lambda value: (value[0], -abs(value[1]) - abs(value[2])))
        zero = next(value[0] for value in scores if value[1:] == (0, 0))
        output.append(dict(id=row["id"], geographic_block=block, best_rgb_correlation=best[0],
                           estimated_shift_yx=list(best[1:]), unshifted_rgb_correlation=zero,
                           gain_from_shift=best[0] - zero))
    return dict(patches=output, rows=len(output), independent_groups=len({block for block, _, _ in selected}),
                zero_shift_best=sum(row["estimated_shift_yx"] == [0, 0] for row in output),
                median_unshifted_correlation=float(np.median([row["unshifted_rgb_correlation"] for row in output])),
                blind_targets_opened=0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-source", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=64)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("Choose at least one development example")
    control = load_control(args.baseline_source)
    project = args.project.resolve(strict=True)
    release, receipt = read_release(control, project, args.receipt_sha256)
    result = check(control, project, release, receipt, args.rows)
    write_json(args.output, result | {"receipt_sha256": args.receipt_sha256})


if __name__ == "__main__":
    main()
