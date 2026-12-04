"""Independently verify the original spatial CP256 and CP512 on one CPU step."""

from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path

from read_point_first512 import CONTRACT, digest, pinned_json


STEP = "1103606.7831"
ROOT = "results/eurosat-geo-d02-spatial-formal512-v1/continuous"
USE = "4df75492d56f791695d295039fae640244c6b24ac1d59ed484ddbd8b4385e3ac"
SCOPE = {**CONTRACT, "arm": "spatial", "use_sha256": USE, "use_class": "spatial_first512_only"}


def check_receipts(native, intent, terminal, losses):
    if (native["accounting_columns"] != ["JobIDRaw", "State", "ExitCode"]
            or native["rows"] != [[STEP, "COMPLETED", "0:0"]]
            or (terminal["slurm"], terminal["state"], terminal["first_update"], terminal["last_update"]) !=
               (STEP, "DOSE_WINDOW_CLOSED", 1, 512)
            or terminal["formal_full_dose"] is not False or intent["blind_targets_opened"] is not False
            or (intent["from_step"], intent["planned_stop"]) != (0, 512)
            or any(row["resume_sha256"] is not None or row["execution_use_sha256"] != USE
                   or any(row["contract"].get(k) != v for k, v in SCOPE.items()) for row in (intent, terminal))):
        raise ValueError("Expected the independently observed original fresh spatial 512 terminal and contract")
    if ([x["step"] for x in losses] != list(range(1, 513))
            or any(row["image_presentations"] != row["step"] * 64 or not math.isfinite(row["mean_rank_loss"]) for row in losses)):
        raise ValueError("Every one of the fixed real optimizer updates must retain its complete image count")


def check_checkpoint(torch, run, terminal, step, receipt_pin):
    name = f"cp{step:05d}"
    m = pinned_json(run / f"{name}.json", receipt_pin)
    if m["step"] != step or m["checkpoint"] != f"{name}.pt" or (step == 512 and terminal["checkpoint"] != m):
        raise ValueError("Checkpoint sidecar does not match the original run and boundary")
    actual = run / m["checkpoint"]
    if digest(actual) != m["checkpoint_sha256"]:
        raise ValueError("Checkpoint bytes do not match the original sidecar")
    blob = torch.load(actual, map_location="cpu", weights_only=True)
    opt, rng, model = blob["optimizer"]["state"], blob["rank_rng"], blob["model"]
    cursor = {"epoch":blob["epoch"], "epoch_updates":blob["updates_per_epoch"], "offset":blob["offset"]}
    if (blob["contract"] != terminal["contract"] or blob["step"] != step or blob["schedule"]["last_epoch"] != step
            or step != cursor["epoch"] * cursor["epoch_updates"] + cursor["offset"] or len(opt) != 12
            or {float(s["step"]) for s in opt.values()} != {step} or len(rng) != 8 or not model["output.weight"].count_nonzero()
            or any(not torch.isfinite(v).all() for v in model.values())):
        raise ValueError("Incomplete model, optimizer, scheduler or exact sample cursor")
    for rank in rng:
        if (set(rank) != {"cpu", "dcu"}
                or any(x.ndim != 1 or x.dtype != torch.uint8 or x.numel() == 0 for x in rank.values())):
            raise ValueError("A rank has an invalid CPU or DCU RNG witness")
    dev = m["development"]
    scores = dev["geographic_macro_mae"]
    if ((dev["rows"],dev["blocks"],dev["failures"]) != (3069,108,0)
            or set(scores) != {"spatial","rgb_ridge"}
            or any(len(v) != 3 or any(not math.isfinite(x) or x < 0 for x in v) for v in scores.values())):
        raise ValueError("Full matched development cohort, three index-scale scores and baseline all required")
    return {"step":step,"checkpoint_sha256":m["checkpoint_sha256"],"checkpoint_metadata_sha256":receipt_pin,
            "optimizer_states":len(opt),"rank_rng_records":len(rng),"sample_cursor":cursor,
            "development":{"rows":dev["rows"],"groups":dev["blocks"],"geographic_macro_mae":scores,
                           "scored_pixels":dev["scored_pixels"],"versus_ridge":dev["comparisons"]["spatial_minus_rgb_ridge"]}}


def main():
    import torch

    cli = ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("native_accounting", type=Path)
    for kind in ("native","terminal","cp256","cp512"):
        cli.add_argument(f"--{kind}-sha",required=True)
    a=cli.parse_args()
    if torch.cuda.device_count() != 0 or not os.environ.get("SLURM_STEP_ID","").isdecimal():
        raise ValueError("One numbered CPU-only independent checkpoint reader is required")
    run = a.project.resolve(strict=True) / ROOT
    out = run / "independent-first512-readback.json"
    if out.exists() or out.is_symlink():
        raise ValueError("Check the original unused independent output path")
    account = pinned_json(a.native_accounting,a.native_sha)
    terminal = pinned_json(run/"terminal.json",a.terminal_sha)
    intent = json.loads((run/"intent.json").read_bytes())
    losses = [json.loads(line) for line in (run/"loss.jsonl").read_bytes().splitlines()]
    check_receipts(account,intent,terminal,losses)
    results = [check_checkpoint(torch,run,terminal,s,pin) for s,pin in ((256,a.cp256_sha),(512,a.cp512_sha))]
    value = {"training_step":STEP,"reader_step":f'{os.environ["SLURM_JOB_ID"]}.{os.environ["SLURM_STEP_ID"]}',
             "terminal_sha256":a.terminal_sha,"accounting_sha256":a.native_sha,
             "stage_updates":512,"total_example_presentations":32768,"checkpoints":results,
             "training_restarted":False,"zero_dcu":True,"blind_inputs_opened":False}
    with out.open("x",encoding="utf-8") as f:
        json.dump(value,f,sort_keys=True,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
