"""Verify original EuroSAT point CP256/512 without loading image inputs."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path


ORIGINAL_STEP = "1103606.7792"
RUN = Path("results/eurosat-geo-d02-point-formal512-v1/continuous")
OUTPUT = "independent-first512-readback.json"
VIEW_SHA = "3abcbb0c6582db5969e2fe6274d47aa8bc0d2293a12a31c337d4224e2b4d2768"
USE_SHA = "036a1b882930f7717981da11401b6f23ba87749b438c293f33169428d138ad5b"
CONTROL_SHA = "340aa446e461d7bc1f6d5309944f418dca7b7d1307eebdef63a0ef369417f076"
DOSE = 512
DIGEST_SIZE = 1 << 20
CONTRACT = {"arm": "point", "world": 8, "view_sha256": VIEW_SHA, "use_sha256": USE_SHA,
            "release_sha256": CONTROL_SHA, "horizon": 1536, "global_batch": 64,
            "seed": 38167, "learning_rate": 0.0003, "workers_per_rank": 0,
            "use_class": "point_first512_only"}


def digest(path):
    h = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(DIGEST_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


def pinned_json(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Original receipt bytes differ: {path.name}")
    return json.loads(raw)


def exact_terminal(accounting, intent, terminal, losses):
    if (accounting["accounting_columns"] != ["JobIDRaw", "State", "ExitCode"]
            or accounting["rows"] != [[ORIGINAL_STEP, "COMPLETED", "0:0"]]):
        raise ValueError("Require the observed exact terminal-success accounting")
    if (terminal["state"] != "DOSE_WINDOW_CLOSED" or terminal["slurm"] != ORIGINAL_STEP
            or terminal["first_update"] != 1 or terminal["last_update"] != DOSE
            or terminal["formal_full_dose"] is not False or terminal["resume_sha256"] is not None
            or intent["from_step"] != 0 or intent["planned_stop"] != DOSE or intent["resume_sha256"] is not None
            or intent["blind_targets_opened"] is not False
            or any(record["execution_use_sha256"] != USE_SHA for record in (intent, terminal))
            or any(record["contract"].get(key) != value for record in (intent, terminal)
                   for key, value in CONTRACT.items())):
        raise ValueError("Actual initial point window is outside the exact fresh 512-step scope")
    if ([row["step"] for row in losses] != list(range(1, DOSE + 1))
            or any(row["image_presentations"] != row["step"] * 64 or not math.isfinite(row["mean_rank_loss"])
                   for row in losses)):
        raise ValueError("Exact successful update accounting does not close all 512 steps")


def summarize_dev(doc):
    dev = doc["development"]
    if dev["rows"] != 3069 or dev["blocks"] != 108 or dev["failures"] != 0:
        raise ValueError("Development score must cover every fixed image and geographic group")
    scores = dev["geographic_macro_mae"]
    if (set(scores) != {"point", "rgb_ridge"}
            or any(len(values) != 3 or any(not math.isfinite(x) or x < 0 for x in values)
                   for values in scores.values())):
        raise ValueError("Targets must report finite error for all three indices in both arms")
    pair = dev["comparisons"]["point_minus_rgb_ridge"]
    ci = pair["mean_ci95"]
    if len(ci) != 2 or not all(math.isfinite(x) for x in ci) or ci[0] > ci[1]:
        raise ValueError("Invalid geographic-bootstrap comparison")
    return {"geographic_macro_mae": scores, "mean_delta": pair["mean_delta"], "mean_ci95": ci,
            "rows": dev["rows"], "groups": dev["blocks"], "scored_pixels": dev["scored_pixels"]}


def read_checkpoint(torch, run, terminal, step, digest_for_receipt):
    name = f"cp{step:05d}"
    marker = pinned_json(run / f"{name}.json", digest_for_receipt)
    if marker["step"] != step or marker["checkpoint"] != f"{name}.pt":
        raise ValueError("Unexpected checkpoint original path or global step")
    if step == DOSE and terminal["checkpoint"] != marker:
        raise ValueError("CP512 does not agree with the original terminal receipt")
    target = run / marker["checkpoint"]
    checkpoint_pin = digest(target)
    if checkpoint_pin != marker["checkpoint_sha256"]:
        raise ValueError("Original checkpoint content differs from its marker")
    blob = torch.load(target, map_location="cpu", weights_only=True)
    if (blob["contract"] != terminal["contract"] or blob["step"] != step or blob["schedule"]["last_epoch"] != step
            or blob["step"] != blob["epoch"] * blob["updates_per_epoch"] + blob["offset"]):
        raise ValueError("Saved exact point sampler, schedule, or origin differs")
    optimizer = blob["optimizer"]["state"]
    rngs = blob["rank_rng"]
    model = blob["model"]
    if (len(optimizer) != 12 or {float(x["step"]) for x in optimizer.values()} != {step}
            or len(rngs) != 8 or not model["output.weight"].count_nonzero()
            or any(not torch.isfinite(x).all() for x in model.values())):
        raise ValueError("Restored point model, optimizer or rank RNG does not match the training scope")
    for rank in rngs:
        if (set(rank) != {"cpu", "dcu"} or
                any(x.ndim != 1 or x.dtype != torch.uint8 or x.numel() == 0 for x in rank.values())):
            raise ValueError("Incomplete per-rank CPU or DCU RNG state")
    return {"step": step, "checkpoint_sha256": checkpoint_pin, "checkpoint_metadata_sha256": digest_for_receipt,
            "optimizer_states": len(optimizer), "rank_rng_records": len(rngs),
            "sample_cursor": {"epoch": blob["epoch"], "offset": blob["offset"], "epoch_updates": blob["updates_per_epoch"]},
            "development": summarize_dev(marker)}


def main():
    import torch

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("accounting", type=Path)
    for key in ("accounting", "terminal", "cp256", "cp512"):
        parser.add_argument(f"--{key}-sha", required=True)
    args = parser.parse_args()
    run = args.project.resolve(strict=True) / RUN
    if (torch.cuda.device_count() != 0 or not os.environ.get("SLURM_STEP_ID", "").isdecimal()
            or (run / OUTPUT).exists() or (run / OUTPUT).is_symlink()):
        raise ValueError("Require a unique original CPU-only checkpoint-verification step")
    accounting = pinned_json(args.accounting, args.accounting_sha)
    terminal = pinned_json(run / "terminal.json", args.terminal_sha)
    intent = json.loads((run / "intent.json").read_bytes())
    losses = [json.loads(line) for line in (run / "loss.jsonl").read_text(encoding="utf-8").splitlines()]
    exact_terminal(accounting, intent, terminal, losses)
    checkpoints = [read_checkpoint(torch, run, terminal, i, marker)
                   for i, marker in ((256, args.cp256_sha), (512, args.cp512_sha))]
    receipt = {"training_step": ORIGINAL_STEP, "reader_step": f'{os.environ["SLURM_JOB_ID"]}.{os.environ["SLURM_STEP_ID"]}',
               "terminal_sha256": args.terminal_sha, "accounting_sha256": args.accounting_sha,
               "stage_updates": DOSE, "total_example_presentations": DOSE * 64, "checkpoints": checkpoints,
               "training_restarted": False, "zero_dcu": True, "blind_inputs_opened": False}
    with (run / OUTPUT).open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, allow_nan=False, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
