"""Join the two private Style18 observations after independent resource cleanup."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
import time


STATE = ("adapter_SHA256", "optimizer_SHA256", "optimizer_progress_SHA256", "buffers_SHA256",
         "modes_SHA256", "scheduler_SHA256", "rng_SHA256", "full_state_SHA256",
         "residual_gradients_SHA256", "learning_rates")
START = ("adapter_SHA256", "state_SHA256", "optimizer_SHA256", "diffusion_scheduler_SHA256", "rng_SHA256")
HEX = re.compile("[a-f0-9]{64}")


def require(ok, code):
    if not ok:
        raise ValueError(code)


def boundary_pair(continuous, resumed, cp10):
    require(set(continuous) == set(resumed) == {"after16", "before17"} and set(cp10) == set(START),
            "EXACT_PAIRED_BOUNDARY_LAYOUT")
    between = {mark: {key: continuous[mark][key] == resumed[mark][key] for key in STATE}
               for mark in continuous}
    within = {arm: {key: pair["after16"][key] == pair["before17"][key] for key in STATE}
              for arm, pair in (("continuous", continuous), ("resume10", resumed))}
    if not all(cp10.values()):
        verdict = "CONTINUOUS_CP10_DIFFERS_FROM_ORIGINAL"
    elif not all(between["after16"].values()):
        verdict = "STATE_ALREADY_DIFFERS_AFTER_STEP16"
    elif not all(between["before17"].values()):
        verdict = "OBSERVED_CHANGE_BETWEEN_AFTER16_AND_BEFORE17"
    else:
        verdict = "NO_STATE_DIFFERENCE_AT_CAPTURED_BOUNDARIES"
    return dict(CP10_semantically_equal=cp10, captured_between_arms=between,
                captured_within_each_arm=within, boundary_disposition=verdict, isolated_cause=None)


def step_rows(folder, mode, read):
    rows = [json.loads(line) for line in read(folder / "steps.jsonl", 65536).splitlines()]
    wanted = range(1,26) if mode == "continuous" else range(11,26)
    require([row["global_step"] for row in rows] == list(wanted) and all(
        row["ordinal"] == (row["global_step"]-1) % 12 and math.isfinite(row["loss"]) and
        math.isfinite(row["preclip_norm"]) and row["preclip_norm"] > 0 for row in rows),
        "EXACT_FULL_FRESH_ARM_UPDATE_DENOMINATOR")
    return {row["global_step"]: row for row in rows}


def load_arm(folder, mode, policy):
    read = policy.exact
    steps = step_rows(folder, mode, read)
    count = 25 if mode == "continuous" else 15
    first = 1 if mode == "continuous" else 11
    policy.journal(folder / "optimizer-journal.jsonl", range(first,26))
    worker = json.loads(read(folder / "worker-result.json", 65536))
    require(worker["passed"] is True and worker["arm"] == mode and worker["actual_optimizer_updates"] == count and
            worker["optimizer_returned_steps"] == list(range(first,26)) and
            worker["optimizer_intended_steps"] == worker["optimizer_returned_steps"] and
            worker["optimizer_completion_uncertain"] is False, "EXACT_FRESH_SUCCESSFUL_WORKER_ARM")
    boundary = folder / "step16-17-private"
    marks = {}
    for mark in ("after16", "before17"):
        item = json.loads(read(boundary / (mark+".json"), 65536))
        require(item["mark"] == mark and (item["global_step_completed"], item["next_global_step"], item["next_data_cursor"])
                == (16,17,4) and all(HEX.fullmatch(item[k]) is not None for k in STATE[:-1])
                and item["learning_rates"] and all(rate == 1e-4 for rate in item["learning_rates"]),
                "EXACT_NATIVE_STEP16_17_BOUNDARY_METADATA")
        pin = item["checkpoint"]
        policy.rehash_output(boundary / (mark+".private.pt"),
                             dict(bytes=pin["bytes"],checkpoint_SHA256=pin["SHA256"]),time.monotonic()+25)
        marks[mark] = item
    step17 = json.loads(read(boundary / "step17-preoptimizer.json",65536))
    options = json.dumps(steps[17]["operands"],sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    require(step17["global_step"] == 17 and step17["ordinal"] == 4 and
            step17["loss"] == steps[17]["loss"] and step17["preclip_norm"] == steps[17]["preclip_norm"]
            and sha256(options).hexdigest() == step17["operands_SHA256"] and
            step17["applied_LR"] == marks["before17"]["learning_rates"] and
            HEX.fullmatch(step17["clipped_gradients_SHA256"]) is not None, "EXACT_STEP17_FORWARD_PREOPTIMIZER_JOIN")
    return worker, marks, step17, steps


def compare(args, policy):
    folders = (args.continuous, args.resume10)
    workers, states, pre, steps = zip(*(load_arm(folder, mode, policy)
        for folder, mode in zip(folders, ("continuous","resume10"), strict=True)), strict=True)
    require(workers[0]["request"] != workers[1]["request"] and workers[0]["step"] != workers[1]["step"]
            and all(worker["step"] not in ("1087656.1139","1103606.3650") for worker in workers),
            "EXACT_TWO_NEW_INDEPENDENTLY_ADMITTED_ARM_STEPS")
    require(all(workers[0][key] == workers[1][key] for key in (
        "physical_PCI", "initial_adapter_hashes_SHA256", "native_train_file_SHA256", "isolated_runtime_versions",
        "torch", "hip", "architecture", "flash_attn_provider", "versions")),
        "EXACT_SAME_DEVICE_PROVIDERS_AND_FRESH_BASE_INITIAL_ADAPTER")
    original = policy.original_reference(args.original)[1][0]
    cps = json.loads(policy.exact(folders[0]/"checkpoint-receipts.json",65536))
    require([row["global_step"] for row in cps] == [10,20,25], "EXACT_NATIVE_CONTINUOUS_CHECKPOINT_CADENCE")
    policy.rehash_output(folders[0]/"checkpoint-10.private.pt",cps[0],time.monotonic()+25)
    restored = json.loads(policy.exact(folders[1]/"restore.json",65536))
    require(restored["restored_boundary_exact"] is True and restored["metadata"]["global_step"] == 10
            and restored["next"]["sample_cursor"] == 10 and restored["checkpoint_SHA256"] == original["checkpoint_SHA256"],
            "EXACT_FRESH_RESTORATION_ORIGINAL_CP10")
    recipe_bytes = [policy.exact(folder/"contract.json",131072) for folder in folders]
    require(recipe_bytes[0] == recipe_bytes[1], "EXACT_PAIRED_SHARED_NOMINAL_RECIPE")
    policy.original_contract(args.original,json.loads(recipe_bytes[0]))
    cp10 = {key:cps[0][key]==original[key] for key in START}
    summary = boundary_pair(*states,cp10)
    return dict(summary, completed_optimizer_updates=[25,15], actual_steps=[worker["step"] for worker in workers],
        boundary_checkpoints=[[arm[k]["checkpoint"] for k in ("after16","before17")] for arm in states],
        original_CP10_SHA256=original["checkpoint_SHA256"], nominal_steps=25, observed_step17_pair=pre,
        step17_operand_identity=pre[0]["operands_SHA256"]==pre[1]["operands_SHA256"],
        step16_loss_pair=[arm[16]["loss"] for arm in steps], formal_recovery_claim=False)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import resume10_policy as policy
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("original","continuous","resume10","result"):
        cli.add_argument("--"+key,type=Path,required=True)
    args = cli.parse_args()
    result = compare(args,policy)
    print(json.dumps(policy.write(args.result,result),sort_keys=True))
