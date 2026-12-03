"""Measure the original VGGT camera head on newly qualified fixed TUM recordings."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
import io
import json
import os
from pathlib import Path, PurePosixPath
import sys
from time import perf_counter

import numpy as np


def checksum(path):
    value = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def inputs(project, claim):
    groups, cases = [], []
    for binding in claim["reports"]:
        path = project / binding["path"]
        if checksum(path) != binding["sha256"]:
            raise ValueError("Frozen zero-card reprojection receipt hash differs")
        report = json.loads(path.read_bytes())
        if (report["slurm"] != claim["data_step"] or report["sequence"] != binding["sequence"]
                or report["passed"] != binding["pairs"] or report["expected"] != binding["pairs"]):
            raise ValueError("The recording is not qualified for all frozen pairs")
        group = report["sequence"]
        if group in groups:
            raise ValueError("Repeated recording")
        groups.append(group)
        if [case["window"] for case in report["pairs"]] != list(range(1, binding["pairs"] + 1)):
            raise ValueError("Fixed pair sequence differs")
        for row in report["pairs"]:
            file = PurePosixPath(row["rgb_file"])
            if (file.name != file.as_posix() or row["state"] != "REPROJECTION_PASSED"
                    or len(row["directions"]) != 2 or not all(x["passed"] for x in row["directions"])):
                raise ValueError("Fixed region is not qualified for inference")
            raw = (path.parent / file).read_bytes()
            if len(raw) != row["rgb_file_bytes"] or sha256(raw).hexdigest() != row["rgb_file_sha256"]:
                raise ValueError("Frozen two-view input bytes differ")
            data = np.load(io.BytesIO(raw), allow_pickle=False)
            truth = np.asarray(row["world_to_camera"], dtype=np.float64)
            if (data.shape != (2, 224, 224, 3) or data.dtype != np.uint8 or truth.shape != (2, 3, 4)
                    or not np.isfinite(truth).all() or not np.allclose(truth[0], np.eye(4)[:3])):
                raise ValueError("Unexpected camera and media layout")
            cases.append((group, row["window"], data, truth, row["rgb_file_sha256"]))
    return cases


def runtime(project, claim):
    import torch
    from gencuda.backends import vggt_training
    from gencuda.runtime import autocast_bf16, synchronize

    backend = Path(vggt_training.__file__).resolve()
    if (version("torch") != claim["torch_distribution"] or torch.version.hip != claim["hip"]
            or checksum(backend) != claim["backend_sha256"] or torch.get_default_dtype() != torch.float32):
        raise ValueError("Expected the pinned VGGT backend and native Torch/HIP runtime")
    upstream = project / claim["upstream"]
    for name, expected in claim["provider"].items():
        if checksum(upstream / "vggt" / name) != expected:
            raise ValueError("Original VGGT upstream provider changed")
    sys.path.insert(0, str(upstream))
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    return torch, vggt_training._module_sha, autocast_bf16, synchronize, VGGT, pose_encoding_to_extri_intri


def evaluate(project, home, claim, output):
    torch, module_sha, autocast, sync, model_type, decode = runtime(project, claim)
    step = os.environ["SLURM_STEP_ID"]
    if (not step.isdecimal() or os.environ["SLURM_JOB_ID"] != claim["parent"] or torch.cuda.device_count() != 1):
        raise ValueError("Expected one assigned DCU in the owned Slurm parent")
    scorer_path = home / claim["scorer"]
    if checksum(scorer_path) != claim["scorer_sha256"]:
        raise ValueError("Canonical pose scorer changed")
    scorer = {"__name__": "vg_tum_score"}
    exec(compile(scorer_path.read_bytes(), str(scorer_path), "exec"), scorer)
    weight = project / claim["weights"]
    with weight.open("rb") as stream:
        stat = os.fstat(stream.fileno())
        hasher = sha256()
        for value in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(value)
        if stat.st_size != claim["weight_bytes"] or hasher.hexdigest() != scorer["WEIGHT_SHA"]:
            raise ValueError("Original base weight identity differs")
        stream.seek(0)
        loaded = torch.load(stream, map_location="cpu", weights_only=True)
        if os.fstat(stream.fileno()).st_mtime_ns != stat.st_mtime_ns:
            raise ValueError("Base weight changed during loading")
    model = model_type(enable_camera=True, enable_point=False, enable_depth=False, enable_track=False)
    missing, extra = model.load_state_dict(loaded.get("model", loaded), strict=False)
    del loaded
    if missing or any(not k.startswith(("point_head.", "depth_head.", "track_head.")) for k in extra):
        raise ValueError("Original model state does not fit the native camera-only configuration")
    if module_sha(model.camera_head) != scorer["BASE_HEAD"] or module_sha(model.aggregator) != scorer["AGGREGATOR"]:
        raise ValueError("Original head or frozen aggregator changed")
    model.eval().requires_grad_(False).cuda()
    cases = inputs(project, claim)
    records = []
    path = output / "records.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as log:
        for group, number, images, truth, expected in cases:
            tensor = torch.from_numpy(images.astype(np.float32)).permute(0, 3, 1, 2).div(255).unsqueeze(0).cuda()
            sync()
            t = perf_counter()
            with torch.inference_mode(), autocast():
                prediction = model(tensor)["pose_enc"]
            sync()
            seconds = perf_counter() - t
            estimates = {"pair_error_deg": None}
            if tuple(prediction.shape) == (1, 2, 9) and prediction.is_cuda and torch.isfinite(prediction).all():
                transforms, _ = decode(prediction.float(), (224, 224), build_intrinsics=False)
                transforms = transforms[0].cpu().numpy()
                if np.isfinite(transforms).all():
                    estimates = scorer["angular_errors"](transforms, truth)
            row = dict(sequence=group, frame_ids=[number], baseline=estimates, updated=estimates,
                       forward_seconds=seconds, inputs_sha256=expected)
            records.append(row)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
    if module_sha(model.camera_head) != scorer["BASE_HEAD"] or module_sha(model.aggregator) != scorer["AGGREGATOR"]:
        raise ValueError("Model evaluation altered weights")
    summarize = scorer["summarize_development"]
    with (output / "result.json").open("x", encoding="utf-8", newline="\n") as file:
        json.dump(dict(slurm=claim["parent"] + "." + step, input_pairs=len(cases), optimizer_updates=0,
                       scope="fixed TUM development recordings, original base camera head",
                       cohort=summarize(records),
                       by_sequence={k: summarize([row for row in records if row["sequence"] == k])
                                    for k in sorted({x[0] for x in cases})},
                       records_sha256=checksum(path)), file, allow_nan=False, indent=2)
        file.write("\n")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "evaluate"))
    for arg in ("project", "home", "output"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    claim = json.loads((a.home / "claim.json").read_bytes())
    if a.action == "preflight":
        cases = inputs(a.project, claim)
        runtime(a.project, claim)
        print(f"VGGT_NATIVE_READY {len(cases)}")
    else:
        evaluate(a.project, a.home, claim, a.output)


if __name__ == "__main__":
    main()
