"""Compare the same-dose EuroSAT point and spatial checkpoints on development."""

from argparse import ArgumentParser
import os
from pathlib import Path

import data_view as inputs
import dense
import native


POINT = "results/eurosat-geo-d02-point-formal512-v1/continuous"
SPATIAL = "results/eurosat-geo-d02-spatial-formal512-v1/continuous"
VIEW = "datasets/eurosat-geo-d02-supervised-only-v2"
VIEW_SHA = "3abcbb0c6582db5969e2fe6274d47aa8bc0d2293a12a31c337d4224e2b4d2768"
PROOF_FILE = "independent-first512-readback.json"
MATCHED = ("world", "view_sha256", "release_sha256", "ridge_sha256",
           "horizon", "global_batch", "seed", "learning_rate", "workers_per_rank")


def verified_model(torch, project, run, arm, proof_sha, ridge):
    original = project / run
    checked = inputs.read(inputs.pin(original / PROOF_FILE, proof_sha))
    if (checked["stage_updates"] != 512 or checked["total_example_presentations"] != 32768
            or checked["blind_inputs_opened"] is not False or checked["zero_dcu"] is not True
            or [x["step"] for x in checked["checkpoints"]] != [256, 512]):
        raise ValueError("Both exact original checkpoints require successful independent re-open")
    last = checked["checkpoints"][-1]
    if (last["optimizer_states"] != 12 or last["rank_rng_records"] != 8
            or last["sample_cursor"] != {"epoch": 1, "epoch_updates": 262, "offset": 250}):
        raise ValueError("Checkpoint optimizer and input dose differ")
    state = native.checkpoint(torch, original / "cp00512.pt", last["checkpoint_sha256"])
    contract = native.validate_state(torch, state)
    if (state["step"] != 512 or contract["arm"] != arm or contract["view_sha256"] != VIEW_SHA
            or not torch.equal(state["model"]["ridge"], torch.as_tensor(ridge))):
        raise ValueError("The exact same RGB-only baseline, data view and checkpoint dose are required")
    model = dense.model(torch, arm, ridge)
    model.load_state_dict(state["model"])
    return model, {k: contract[k] for k in MATCHED}, last["checkpoint_sha256"]


def evaluate(args):
    import torch

    if torch.cuda.device_count() or not os.environ.get("SLURM_STEP_ID", "").isdecimal():
        raise ValueError("This exact run uses one CPU-only step and the development split")
    torch.set_num_threads(1)
    project = args.project.resolve(strict=True)
    control = inputs.load_control(args.control)
    view = project / VIEW
    _, groups, ridge = native.view_data(control, view, VIEW_SHA)
    point, pc, ps = verified_model(torch, project, POINT, "point", args.point_proof_sha, ridge)
    spatial, sc, ss = verified_model(torch, project, SPATIAL, "spatial", args.spatial_proof_sha, ridge)
    if pc != sc:
        raise ValueError("Failed scope match. Do not interpret incomparable training doses")
    patches = native.Patches(control, view, project, groups["dev"])
    scores = dense.evaluate(torch, torch.device("cpu"), patches, [("point", point), ("spatial", spatial)], 8)
    if (scores["rows"], scores["blocks"], scores["failures"]) != (3069, 108, 0):
        raise ValueError("The comparison must score all fixed development images and geographic groups")
    scores.update({"fixed_checkpoint_update": 512, "point_checkpoint_sha256": ps, "spatial_checkpoint_sha256": ss,
                   "view_sha256": VIEW_SHA, "blind_inputs_opened": False, "training_executed": False,
                   "selection": native.fit_decision(scores)})
    dense.write_json(args.output, scores)


def main():
    parser = ArgumentParser(description=__doc__)
    for n in ("project", "control", "output"):
        parser.add_argument(n, type=Path)
    parser.add_argument("--point-proof-sha", required=True)
    parser.add_argument("--spatial-proof-sha", required=True)
    a = parser.parse_args()
    a.output = a.output.resolve()
    if (a.output != a.project.resolve(strict=True) / "results/eurosat-geo-d02-spatial-formal512-v1/paired-development.json"
            or a.output.exists() or a.output.is_symlink()):
        raise ValueError("Use the exact unused paired development result path")
    evaluate(a)


if __name__ == "__main__":
    main()
