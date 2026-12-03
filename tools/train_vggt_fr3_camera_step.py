"""Verify one native VGGT camera-head update and score the fixed Freiburg3 development recording."""

from argparse import ArgumentParser
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

from score_vggt_tum_reprojected import checksum, runtime
from score_vggt_tum_saved_head import pinned_state


def cases(project, claim):
    output = project / claim["dataset"]
    manifest, receipt = output / "manifest.jsonl", output / "receipt.json"
    if (checksum(manifest), checksum(receipt)) != (claim["manifest_sha256"], claim["receipt_sha256"]):
        raise ValueError("Training and development data identity differs")
    metadata = json.loads(receipt.read_bytes())
    counts = claim.get("expected_data_counts", {"train": 24, "development": 12})
    if metadata["slurm"] != claim["data_step"] or metadata["counts"] != counts:
        raise ValueError("Unexpected data qualification or split sizes")
    training, development, ids = [], [], set()
    for index, row in enumerate(map(json.loads, manifest.read_bytes().splitlines())):
        if row["id"] in ids or Path(row["file"]).name != row["file"]:
            raise ValueError("Repeated pair or invalid frozen filename")
        ids.add(row["id"])
        path = output / row["file"]
        raw_bytes = path.read_bytes()
        if sha256(raw_bytes).hexdigest() != row["sha256"]:
            raise ValueError("Frozen RGB-D pair changed")
        with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as archive:
            raw = dict(archive)
        if (raw["images"].shape != (2, 224, 224, 3) or raw["images"].dtype != np.uint8
                or raw["depths"].shape != (2, 224, 224) or raw["depths"].dtype != np.float32
                or raw["intrinsics"].shape != (2, 3, 3) or raw["extrinsics"].shape != (2, 3, 4)
                or not np.allclose(raw["extrinsics"][0], np.eye(4)[:3])
                or not all(np.isfinite(raw[k]).all() for k in ("depths", "intrinsics", "extrinsics"))
                or not np.array_equal(raw["depths"] > 0, raw["point_masks"]) or not raw["point_masks"].sum((1, 2)).min() > 100):
            raise ValueError("Invalid camera, mask or image data")
        raw.update(seq_name=row["recording"], ids=[index])
        {"train": training, "development": development}[row["split"]].append((row, raw))
    actual_counts = {"train": len(training), "development": len(development)}
    if actual_counts != counts or len({row["recording"] for row, _ in training}) != 2:
        raise ValueError("Frozen recording denominator differs")
    return next(item for item in training if item[0]["id"] == claim["update_pair"]), development


def score(torch, model, autocast, decode, angular, batch, truth):
    with torch.inference_mode(), autocast():
        prediction = model(batch["images"])["pose_enc"]
    if tuple(prediction.shape) != (1, 2, 9) or not prediction.is_cuda or not torch.isfinite(prediction).all():
        return {"pair_error_deg": None}
    transforms, _ = decode(prediction.float(), (224, 224), build_intrinsics=False)
    estimate = transforms[0].cpu().numpy()
    return angular(estimate, truth) if np.isfinite(estimate).all() else {"pair_error_deg": None}


def train(project, home, config, output, prepared, provider):
    from gencuda.backends import vggt_training as native

    torch, module_sha, autocast, sync, model_type, decode = provider
    step = os.environ["SLURM_STEP_ID"]
    if not step.isdecimal() or os.environ["SLURM_JOB_ID"] != config["parent"] or torch.cuda.device_count() != 1:
        raise ValueError("Expected one assigned DCU in the owned Slurm parent")
    step = config["parent"] + "." + step
    torch.manual_seed(config["seed"])
    scorer = runpy.run_path(str(home / config["scorer"]))
    starting_state = pinned_state(torch, project / config["weights"], config["weight_bytes"], config["weight_sha256"])
    model = model_type(enable_camera=True, enable_point=False, enable_depth=False, enable_track=False)
    missing, extra = model.load_state_dict(starting_state.get("model", starting_state), strict=False)
    del starting_state
    if missing or any(not k.startswith(("point_head.", "depth_head.", "track_head.")) for k in extra):
        raise ValueError("Original weights do not fit the native camera-only configuration")
    if module_sha(model.camera_head) != scorer["BASE_HEAD"] or module_sha(model.aggregator) != scorer["AGGREGATOR"]:
        raise ValueError("Original head or aggregator identity differs")
    model.eval().requires_grad_(False).cuda()
    (train_row, raw_train), dev = prepared
    dev_batches = [(row, raw["extrinsics"], native._tensor_batch(torch, raw)) for row, raw in dev]
    angular = scorer["angular_errors"]
    baseline = [score(torch, model, autocast, decode, angular, native._device_batch(batch), truth)
                for _, truth, batch in dev_batches]
    model.camera_head.train().requires_grad_(True)
    parameters = list(model.camera_head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    native._vggt_assert_optimizer_binding(optimizer, parameters)
    batch = native._device_batch(native._tensor_batch(torch, raw_train))
    sync()
    start = perf_counter()
    with autocast():
        encodings = model(batch["images"])["pose_enc_list"]
        if not all(value.is_cuda and torch.isfinite(value).all() for value in encodings):
            raise ValueError("Nonfinite or non-device input to the camera loss")
        loss = native._camera_loss(torch, encodings, batch)
    loss.backward()
    grad = float(torch.nn.utils.clip_grad_norm_(parameters, config["gradient_clip"], error_if_nonfinite=True))
    post = float(native._vggt_gradient_norm_before_clip(parameters, torch, "camera_head"))
    if not math.isfinite(float(loss)) or not 0 < post <= config["gradient_clip"] + 1e-6 or not grad > 0:
        raise ValueError("No finite nonzero camera gradient or loss")
    optimizer.step()
    native._vggt_assert_optimizer_state_initialized(optimizer, parameters)
    sync()
    elapsed = perf_counter() - start
    updated_head = module_sha(model.camera_head)
    frozen_sha = module_sha(model.aggregator)
    if updated_head == scorer["BASE_HEAD"] or frozen_sha != scorer["AGGREGATOR"]:
        raise ValueError("Optimizer did not honor the original camera-only training boundary")
    progress = dict(step=1, global_step=1, loss=float(loss), gradient_norm=grad, clipped_gradient_norm=post,
                    update_seconds=elapsed, training_pair=train_row["id"], slurm=step)
    log = output / "loss.jsonl"
    with log.open("x", encoding="utf-8") as file:
        print(json.dumps(progress, allow_nan=False), file=file)
    model.eval()
    records_path = output / "records.jsonl"
    rows = []
    with records_path.open("x", encoding="utf-8") as file:
        for (row, truth, batch), before in zip(dev_batches, baseline, strict=True):
            after = score(torch, model, autocast, decode, angular, native._device_batch(batch), truth)
            record = dict(sequence=row["recording"], frame_ids=batch["ids"], pair_id=row["id"],
                          baseline=before, updated=after, inputs_sha256=row["sha256"])
            rows.append(record)
            print(json.dumps(record, allow_nan=False), file=file, flush=True)
    with (output / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(progress=progress, optimizer_updates=1, optimizer_state_tensors=len(optimizer.state),
                       aggregator_sha256=frozen_sha, updated_head_sha256=updated_head, base_head_sha256=scorer["BASE_HEAD"],
                       development=scorer["summarize_development"](rows), records_sha256=checksum(records_path),
                       frozen_blind_pairs_consumed=0, recipe="native camera loss/AdamW/BF16, frozen aggregator",
                       peak_allocated_bytes=torch.cuda.max_memory_allocated()), stream, allow_nan=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "evaluate"))
    for arg in ("project", "home", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    config = json.loads((args.home / "claim.json").read_bytes())
    if checksum(args.home / config["scorer"]) != config["scorer_sha256"]:
        raise ValueError("Canonical development scorer changed")
    prepared = cases(args.project, config)
    provider = runtime(args.project, config)
    if args.action == "preflight":
        print(f"VGGT_FR3_NATIVE_READY {len(prepared[1])}")
    else:
        train(args.project, args.home, config, args.output, prepared, provider)


if __name__ == "__main__":
    main()
