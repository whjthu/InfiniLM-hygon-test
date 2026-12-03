"""TUM metric depth-completion inputs and a frozen-VGGT residual head."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path


COUNTS = {"train": (4800, 3), "dev": (720, 1), "test": (1120, 1)}
DIVISOR = 5000


def content(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Frozen input SHA differs: {path.name}")
    return raw


def rows(path, expected):
    return [json.loads(line) for line in content(path, expected).splitlines() if line.strip()]


def release(project, relative, receipt_sha):
    base = (project / relative).resolve(strict=True)
    if not base.is_relative_to(project):
        raise ValueError("Depth release must be in the shared project")
    receipt = json.loads(content(base / "receipt.json", receipt_sha))
    files = receipt["outputs"]
    meta = {row["id"]: row for row in rows(base / "assets.private.jsonl", files["assets.private.jsonl"]["sha256"])}
    splits, all_groups, used = {}, set(), set()
    for phase, (count, group_count) in COUNTS.items():
        name = phase + ".jsonl"
        roster = rows(base / name, files[name]["sha256"])
        groups = set()
        admitted = []
        for row in roster:
            ident = row["id"]
            entry = meta[ident]
            if (ident in used or entry["split"] != phase or row["depth_divisor_per_meter"] != DIVISOR
                    or ("dense_target_png" in row) != (phase != "test") or row["observations"] < 16):
                raise ValueError("Duplicate item, wrong metric units, or test target leakage")
            used.add(ident)
            groups.add(entry["group"])
            admitted.append((row, entry))
        if (len(roster) != count or len(groups) != group_count or all_groups & groups
                or receipt["counts"][phase] != {"rows": count, "groups": group_count}):
            raise ValueError("Wrong TUM depth cohort or trajectory across splits")
        all_groups.update(groups)
        splits[phase] = admitted
    if used != meta.keys():
        raise ValueError("TUM manifest and registered raster roster differ")
    return splits, receipt


def png(project, name, expected, *, color):
    import numpy as np
    from PIL import Image

    source = Path(name).resolve(strict=True)
    if not source.is_relative_to(project):
        raise ValueError("Depth raster is outside the shared project")
    with Image.open(BytesIO(content(source, expected)), formats=("PNG",)) as image:
        if color:
            return np.asarray(image.convert("RGB")).copy()
        value = np.asarray(image)
        if value.ndim != 2 or value.dtype.kind not in "ui" or value.min() < 0 or value.max() > 65535:
            raise ValueError("Expected unsigned 16-bit depth codes")
        return value.astype(np.uint16)


def load_item(project, row, asset):
    import numpy as np

    rgb = png(project, row["rgb"], asset["rgb_sha256"], color=True)
    sparse = png(project, row["sparse_depth_png"], asset["sparse_sha256"], color=False)
    if rgb.shape[:2] != sparse.shape or np.count_nonzero(sparse) != row["observations"]:
        raise ValueError("Sparse raster geometry or observed count differs")
    dense = None
    if "dense_target_png" in row:
        raw = png(project, row["dense_target_png"], asset["depth_sha256"], color=False)
        mask = sparse != 0
        if raw.shape != sparse.shape or not np.array_equal(raw[mask], sparse[mask]):
            raise ValueError("Sparse observations differ from the calibrated reference at their recorded points")
        dense = raw.astype(np.float32) / DIVISOR
    return rgb, sparse.astype(np.float32) / DIVISOR, dense


def completion_head(torch):
    layers = torch.nn
    last = layers.Conv2d(24, 1, kernel_size=1)
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)
    return layers.Sequential(layers.Conv2d(6, 24, 3, padding=1), layers.SiLU(),
                             layers.Conv2d(24, 24, 3, padding=2, dilation=2), layers.SiLU(),
                             layers.Conv2d(24, 24, 3, padding=4, dilation=4), layers.SiLU(), last)


def build_native(torch, model_type, pinned_state, weights, weight_bytes, weight_sha):
    state = pinned_state(torch, weights, weight_bytes, weight_sha)
    model = model_type(enable_camera=False, enable_point=False, enable_depth=True, enable_track=False)
    missing, extra = model.load_state_dict(state.get("model", state), strict=False)
    if missing or any(not k.startswith(("camera_head.", "point_head.", "track_head.")) for k in extra):
        raise ValueError("Frozen checkpoint does not match VGGT aggregator and DPT depth head")
    if model.depth_head is None or model.aggregator is None:
        raise ValueError("Expected the original VGGT DPT depth path")
    return model.eval().requires_grad_(False)


def estimate(torch, native, head, rgb, sparse):
    """RGB [B,3,H,W] in [0,1], sparse [B,1,H,W] in meters. No dense target enters this path."""
    nnf = torch.nn.functional
    height, width = rgb.shape[-2:]
    native_h = max(14, 14 * round(224 * height / min(height, width) / 14))
    native_w = max(14, 14 * round(224 * width / min(height, width) / 14))
    with torch.no_grad():
        sample = nnf.interpolate(rgb, size=(native_h, native_w), mode="bilinear", align_corners=False)
        raw = native(sample[:, None])["depth"]
        if raw.ndim != 5 or raw.shape != (rgb.shape[0], 1, native_h, native_w, 1):
            raise ValueError("Unexpected native VGGT depth output geometry")
        native_depth = nnf.interpolate(raw[:, 0].permute(0, 3, 1, 2).float(), size=(height, width),
                                       mode="bilinear", align_corners=False)
        observed = torch.isfinite(sparse) & (sparse > 0)
        scales = []
        for meters, relative, mask in zip(sparse, native_depth, observed, strict=True):
            valid = mask & torch.isfinite(relative) & (relative > 0)
            if int(valid.sum()) < 16:
                raise ValueError("Too few finite sparse observations for metric calibration")
            scales.append((meters[valid] / relative[valid]).median())
        calibrated = native_depth * torch.stack(scales).view(-1, 1, 1, 1)
        if not bool((torch.isfinite(calibrated) & (calibrated > 0)).all()):
            raise ValueError("Nonfinite or nonpositive native metric prediction")
    sparse = torch.where(observed, sparse, torch.zeros_like(sparse))
    channels = torch.cat((rgb, torch.log1p(calibrated), torch.log1p(sparse), observed.float()), dim=1)
    prediction = calibrated * torch.exp(2 * torch.tanh(head(channels)))
    return torch.where(observed, sparse, prediction), torch.where(observed, sparse, calibrated)


def training_loss(torch, prediction, sparse, dense):
    valid = torch.isfinite(dense) & (dense > 0) & ~(torch.isfinite(sparse) & (sparse > 0))
    if not bool(valid.any()):
        raise ValueError("No valid dense target at missing sparse pixels")
    return torch.nn.functional.smooth_l1_loss(prediction[valid], dense[valid], beta=0.1)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("release")
    parser.add_argument("receipt_sha256")
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    splits, receipt = release(project, args.release, args.receipt_sha256)
    verified = {}
    for phase, roster in splits.items():
        rgb, sparse, target = load_item(project, *roster[0])
        verified[phase] = {"rows": len(roster), "verified_png_shape": list(rgb.shape),
                           "sparse_observations": int((sparse > 0).sum()), "dense_opened": target is not None}
    print(json.dumps({"splits": verified, "formal_training_authorized": receipt["formal_training_authorized"],
                      "prediction_or_training_ran": False}, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
