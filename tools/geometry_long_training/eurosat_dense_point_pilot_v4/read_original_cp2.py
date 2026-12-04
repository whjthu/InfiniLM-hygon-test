"""Verify the original GEO-D02 7731 CPU checkpoint without opening media or running a model."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import sys


STEP = "1103606.7731"
TRAIN_DIR = "results/eurosat-geo-d02-point-pilot-v3/continuous"
TERMINAL_SHA = "fe94e7f770836cb7bea7d21c0e88a479c27f433a094223d31575c98c5831b15a"
CHECKPOINT_SHA = "3dfe3fd7ddbeb77d56c92ef6c395998ce16ca1d2e25bbd3fa0f0030d31b03568"
NATIVE_SHA = "85d636d3e2717804ab638076f330b910bfaff1f2d59c82e0e736841264a7f5ab"
VIEW_SHA = "3abcbb0c6582db5969e2fe6274d47aa8bc0d2293a12a31c337d4224e2b4d2768"
USE_SHA = "1dac7e49d62e7601789ed8d0211c96f79b02f95cd9783d498279a50f26e24f57"
DEPS = {
    "native.py": NATIVE_SHA,
    "data_view.py": "eb2f99077d37b6433dd0a2bfeb91863e98524c1ed18af909563d4e97dc175b4f",
    "dense.py": "56bff1d01b5c1b0bec0873a6aef3783860275b51f535e836694eac3d44570a44",
    "alignment.py": "e87d11aee41ed3ba78a6e18846642bcf4cda01c16f181ebefece3cee677c5d51",
}


def pinned(path, key):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != key:
        raise ValueError(f"Original checkpoint metadata or code differs: {path.name}")
    return payload


def accounting(path, pin):
    value = json.loads(pinned(path, pin))
    if (value["accounting_columns"] != ["JobIDRaw", "State", "ExitCode"]
            or value["rows"] != [[STEP, "COMPLETED", "0:0"]]):
        raise ValueError("Independent readback requires exact C0 of the original 7731 step")


def reload(project, provider, native_accounting, accounting_sha):
    import torch

    if torch.cuda.device_count() != 0 or not os.environ.get("SLURM_STEP_ID", "").isdecimal():
        raise ValueError("Use one actual numbered zero-device reload job")
    accounting(native_accounting, accounting_sha)
    source = (project / TRAIN_DIR).resolve(strict=True)
    terminal = json.loads(pinned(source / "terminal.json", TERMINAL_SHA))
    if (terminal["slurm"] != STEP or terminal["first_update"] != 1 or terminal["last_update"] != 2
            or terminal["state"] != "DOSE_WINDOW_CLOSED" or terminal["formal_full_dose"] is not False
            or terminal["checkpoint"]["checkpoint"] != "cp00002.pt"
            or terminal["checkpoint"]["checkpoint_sha256"] != CHECKPOINT_SHA):
        raise ValueError("Original fixed dose and terminal receipt disagree")
    losses = [json.loads(line) for line in (source / "loss.jsonl").read_text().splitlines()]
    if ([row["step"] for row in losses] != [1, 2] or [row["image_presentations"] for row in losses] != [64, 128]):
        raise ValueError("The original two real update records do not close")
    for name, key in DEPS.items():
        pinned(provider / name, key)
    sys.path.insert(0, str(provider))
    import native

    if Path(native.__file__).resolve() != provider / "native.py":
        raise ValueError("Unexpected checkpoint format provider")
    state = native.checkpoint(torch, source / "cp00002.pt", CHECKPOINT_SHA)
    config = native.validate_state(torch, state)
    subset = {key: config[key] for key in ("arm", "horizon", "world", "global_batch", "view_sha256", "use_sha256")}
    if (state["step"] != 2 or state["schedule"]["last_epoch"] != 2 or subset != {
            "arm": "point", "horizon": 1536, "world": 8, "global_batch": 64,
            "view_sha256": VIEW_SHA, "use_sha256": USE_SHA}):
        raise ValueError("Saved CP2 optimization scope does not match original use")
    opt = state["optimizer"]["state"].values()
    if not opt or any(float(p["step"]) != 2 for p in opt):
        raise ValueError("Restored optimizer does not contain two real updates")
    for rank in state["rank_rng"]:
        if set(rank) != {"cpu", "dcu"} or any(x.ndim != 1 or x.dtype != torch.uint8 or x.numel() == 0 for x in rank.values()):
            raise ValueError("Invalid saved CPU and accelerator RNG")
    return {"original_step": STEP, "cp2_sha256": CHECKPOINT_SHA, "accounting_sha256": accounting_sha,
            "updates": 2, "optimizer_states": len(opt), "rank_rng_records": len(state["rank_rng"]),
            "global_batch": 64, "horizon": 1536, "actual_row_exposures": 128,
            "zero_dcu": True, "model_executed": False, "media_opened": False}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "provider", "native_accounting", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--accounting-sha", required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    output = args.output.parent.resolve(strict=True) / args.output.name
    allowed = project / TRAIN_DIR / "independent-cp2-verify.json"
    if output != allowed or output.exists() or output.is_symlink():
        raise ValueError("Use the one independent checkpoint receipt path")
    result = reload(project, args.provider.resolve(strict=True), args.native_accounting, args.accounting_sha)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
