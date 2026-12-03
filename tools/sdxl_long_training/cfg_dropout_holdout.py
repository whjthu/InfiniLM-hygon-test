"""Bind and score .4214 versus .4405 on matched SDXL denoising inputs."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from random import Random

from data import digest, identity, sample_seeds, write
from half_lr_holdout import anchors, pinned, value_rows
from holdout_denoising import checked_arm, plan as denoising_plan


CONTROL = "1194900.4214"
CANDIDATE = "1194900.4405"
ORIGINAL64 = "8a31f459c67916f101dbff309274c2e77e0a242f95cb97a971e8937f7469306d"
ADMITTED = "90a9e12bf6abb2acb5a2ddb905a8d10fd58014cb3888677d7eb300b9d296c982"
INITIAL = "8784eab675398e9be2eb382d21e3765f0f7973d77a23ba234f5b64051187ba78"
DROP_SLOTS = "1247e343b5f97d441974f7f23ecb436f85f71c230996007d68b9866d8a4060e8"


def batches(run):
    logged = [json.loads(row) for row in (run / "loss.jsonl").read_bytes().splitlines() if row]
    updates = [row for row in logged if "optimizer_updates" in row]
    if ([row["global_step"] for row in updates] != list(range(1, 81))
            or any(row["optimizer_updates"] != row["global_step"] or row["samples_seen"] != 128 * row["global_step"]
                   for row in updates)):
        raise ValueError("Expected exactly 80 full 128-exposure records")
    return [row["batch_sha256"] for row in updates]


def bind(control, candidate, original, terminal_hash, archive, output):
    control = control.resolve(strict=True)
    candidate = candidate.resolve(strict=True)
    reference = pinned(control / "result.json", "cf68a20903f07188ff139fe91175610f060d878fddffed00ee8b57644e493862")
    trial = pinned(candidate / "result.json", terminal_hash)
    a, old = checked_arm(control)
    b, new = checked_arm(candidate)
    keys = ("weights", "weights_manifest_sha", "seed", "manifest_sha", "data_root",
            "resolution", "objective", "admitted_sha", "learning_rate", "batch", "scope")
    control_batches, candidate_batches = batches(control), batches(candidate)
    if ((a["step"], b["step"]) != (CONTROL, CANDIDATE) or any(old[k] != new[k] for k in keys)
            or (old["resolution"], old["learning_rate"], old["batch"]) != (512, 1e-4, 128)
            or (reference["final_step"], trial["final_step"]) != (80, 80)
            or reference["initial_adapter_sha256"] != INITIAL or trial["initial_adapter_sha256"] != INITIAL
            or old["admitted_sha"] != ADMITTED or control_batches != candidate_batches):
        raise ValueError("Terminal SDXL pair differs in frozen training identities or sample order")
    drop_path = candidate / "prompt-dropout.json"
    dropped = json.loads(drop_path.read_bytes())
    expected = [[slot for slot in range(128)
                 if int(identity(["sdxl-cfg-drop-v1", old["seed"], step, slot]), 16) * 10 < 2**256]
                for step in range(80)]
    if (dropped["policy"] != "sha256-global-slot-10-percent-v1"
            or dropped["drop_total"] != 1061 or dropped["planned_exposures"] != 10240
            or dropped["drop_slot_sha256"] != DROP_SLOTS or identity(expected) != DROP_SLOTS
            or dropped["drop_by_step"] != list(map(len, expected))):
        raise ValueError("Observed structured condition-dropout witness differs")
    inputs = anchors(original, ORIGINAL64, Path(old["admitted"]), ADMITTED)
    bound = denoising_plan([control, candidate], archive, output, sample_count=256)
    for name, value in inputs.items():
        write(output / name, value)
    receipt = dict(schema=1, binding=bound, fixed_denoising=digest(output / "matched-denoising256.json"),
                   fixed_generation=digest(output / "generation64.json"), training_batch_sha256=identity(control_batches),
                   dropout_receipt_sha256=digest(drop_path), training_result_sha256=terminal_hash)
    write(output / "cfg-evaluation-binding.json", receipt)
    return receipt


def score(output, anchor_sha, results_sha):
    frozen = pinned(output / "matched-denoising256.json", anchor_sha)
    result = pinned(output / "result.json", results_sha)
    data = pinned(output / "plan.json", result["plan_sha256"])
    cases = data["samples"]
    seed = data["config"]["seed"]
    rows = [{**row, "seeds": list(sample_seeds(seed, -2, i))} for i, row in enumerate(cases)]
    if (len(rows) != 256 or frozen["samples"] != rows or frozen["admitted_sha256"] != ADMITTED
            or data["admitted_sha256"] != ADMITTED or set(data["arms"]) != {CONTROL, CANDIDATE}):
        raise ValueError("Expected the frozen 256-photo matched denoising evaluation")
    ids = {row["id"] for row in cases}
    arms = {arm: value_rows(output / f"{arm}.jsonl", result["scores"][arm]["rows_sha256"], ids)
            for arm in ("base", CONTROL, CANDIDATE)}
    valid = []
    groups = defaultdict(list)
    for row in cases:
        first, second = (arms[arm].get(row["id"]) for arm in (CONTROL, CANDIDATE))
        if first is not None and second is not None:
            valid.append((first, second))
            groups[row["group"]].append(second - first)
    change = sum(b - a for a, b in valid) / len(valid) if valid else None
    limits = None
    if len(valid) == len(cases) and len(groups) >= 2:
        rng = Random(20260911)
        grouped = list(groups.values())
        draws = []
        for _ in range(2000):
            selected = rng.choices(grouped, k=len(grouped))
            draws.append(sum(sum(g) for g in selected) / sum(len(g) for g in selected))
        draws.sort()
        limits = [draws[50], draws[1949]]
    return dict(schema=1, planning_rows=len(cases), valid_pairs=len(valid), valid_groups=len(groups),
                arm_failures={arm: sum(rows.get(i) is None for i in ids) for arm, rows in arms.items()},
                candidate_minus_control=change, group_bootstrap_95=limits, generation_quality_verified=False,
                evaluation_step=result["step"], evaluation_result_sha256=results_sha)


def main():
    ap = ArgumentParser(description=__doc__)
    stages = ap.add_subparsers(dest="phase", required=True)
    setup = stages.add_parser("bind")
    for key in ("control", "candidate", "original", "archive", "output"):
        setup.add_argument(key, type=Path)
    setup.add_argument("--terminal-sha", required=True)
    judge = stages.add_parser("score")
    judge.add_argument("output", type=Path)
    judge.add_argument("--anchor-sha", required=True)
    judge.add_argument("--result-sha", required=True)
    a = ap.parse_args()
    if a.phase == "bind":
        result = bind(a.control, a.candidate, a.original, a.terminal_sha, a.archive, a.output)
    else:
        result = score(a.output, a.anchor_sha, a.result_sha)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
