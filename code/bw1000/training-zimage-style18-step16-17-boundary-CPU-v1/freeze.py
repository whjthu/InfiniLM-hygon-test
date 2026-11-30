"""Read the original receipts and freeze the observed Style18 16/17 boundary."""
import argparse
import ast
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
import stat


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DAY = "results/bw1000/2026-11-26"
SCOPE = "b90028e67ec347cd8c3beb72fc0c4aa1"
ROUTE = "code/bw1000/t07-style18-resume10-b90028e67ec3-v2/"
REFERENCE = {
    "scalar_receipt": ("local-only/t07-style18-original3650-readonly-earliest-step-numeric-boundary-b68c3465917c42d08b49e55517a5c7c1/receipt.json",
                       "9de2a47bae2797ed5094e4088e4c87ceb0f5e90e110f01bfefcb2d38a9907b3f", 7897),
    "terminal_receipt": ("local-only/t07-style18-v2-original-b90028-terminal-after-15-6508aad6e8434c7dae4294c9cd933f5a/receipt.json",
                         "17ea567c6ba5f550b3974524340bb62f5b7a1e090c39ca14db3afeb8a4b07d01", 4541),
    "public_scalar": (DAY + "/training-t07-3650-style18-first-recorded-loss-and-grad-norm-drift-step17.json",
                      "d825bebc01c21e0549eba0fb10358cd1572970ccce59b9fcdea167223e5ac8fb", 32768),
    "public_terminal": (DAY + "/training-t07-3650-style18-from-CP10-15-updates-and-numerical-recovery-failure.json",
                        "a94cd1c70a708d36a3cccc7eda292b705a4e9902d19cc7db49283d8da9394cd3", 32768),
    "original_cp10": (DAY + "/training-zimage-style18-original-cp10-and-native25-journal-live-verification.json",
                      "21bc69ef718b9e18f1976b25e511cf6e41dd56782036d13b86856ed054f7cbab", 16384),
    "v2_loop": (ROUTE + "training_loop.py", "22cbbc56df3a3be8ffdb6ce91440fefcad271d3cbee622c7d7b35cb39616253b", 16384),
    "original_claim": ("code/bw1000/training-zimage-style18-native25-resume20-v3/CLAIM.json",
                       "0bc1cd6ff9d1dc364d3530e02b332d6b1d9533056fbb1ebdde71d74a38601a73", 4314),
    "train_input_pin": ("coordination/training/zimage-style18-target-train-inputs-v1.json",
                        "a06c29c8af3d56ed8192c39f63063db82bf67a14b75ba1fb2913202155d1ea09", 4960),
}
STEPS = list(range(11, 26))
LIMIT = 1e-6


def need(ok, error):
    if not ok:
        raise ValueError(error)


def pin(raw):
    return {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}


def read_exact(path, size, digest):
    need(path.resolve(strict=True) == path, "EXACT_ORIGINAL_LOCAL_PATH")
    before = path.stat()
    identity = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        raw = stream.read(size + 1)
        final = os.fstat(stream.fileno())
    need(stat.S_ISREG(opened.st_mode) and len(raw) == opened.st_size <= size and
         identity(before) == identity(opened) == identity(final) == identity(path.stat()) and
         pin(raw)["SHA256"] == digest, "EXACT_PINNED_ORIGINAL_BYTES")
    return raw


def authoritative(document, request):
    need(document["authority_verified"] is document["payload_flushed"] is document["remote_received"] is True and
         document["request"] == document["response"]["request"] == request and document["rc"] == 0,
         "EXACT_AUTHENTICATED_ORIGINAL_READER")
    return document["response"]


def source_recipe(source):
    parsed = ast.parse(source)
    calls = [node for node in ast.walk(parsed) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
    def keyword(call_name, field):
        selected = [node for node in calls if node.func.attr == call_name]
        need(len(selected) == 1, "EXACT_FROZEN_NATIVE_RECIPE_SOURCE")
        return next(ast.literal_eval(item.value) for item in selected[0].keywords if item.arg == field)
    need(keyword("AdamW", "lr") == 0.0001 and keyword("AdamW", "weight_decay") == 0.01 and
         keyword("build_contract", "max_steps") == 25, "EXACT_ORIGINAL_POSITIVE_LR_AND_25_STEP_CONTRACT")
    return {"configured_constant_lr": 0.0001, "nominal_steps": 25, "weight_decay": 0.01,
            "historical_stepwise_applied_LR_recorded": False}


def step_window(rows):
    need([row["step"] for row in rows] == STEPS, "EXACT_ALL_PAIRED_UPDATE_ORDINALS")
    for row in rows:
        need(type(row["source_ordinal"]) is int and row["source_ordinal"] == (row["step"] - 1) % 12 and
             re.fullmatch("[0-9a-f]{64}", row["equal_input_operands_SHA256"]), "EXACT_NATIVE_TRAIN_INPUT_LINEAGE")
        for stem in ("loss", "preclip_norm"):
            left, right = row[f"continuous_{stem}"], row[f"resumed_{stem}"]
            need(all(type(value) in (int, float) and isfinite(value) and value >= 0 for value in (left, right)) and
                 row[f"{stem}_absolute_difference"] == abs(left - right), "EXACT_OBSERVED_SCALAR_ARITHMETIC")
    for stem in ("loss", "preclip_norm"):
        key = f"{stem}_absolute_difference"
        need(next((row["step"] for row in rows if row[key] != 0), None) ==
             next((row["step"] for row in rows if row[key] > LIMIT), None) == 17,
             "EXACT_FIRST_SCALAR_DRIFT_AT_GLOBAL_STEP17")
    return [row for row in rows if row["step"] in (16, 17)]


def freeze(repo):
    files = {key: read_exact(repo / path, size, digest) for key, (path, digest, size) in REFERENCE.items()}
    docs = {key: json.loads(raw) for key, raw in files.items() if key != "v2_loop"}
    scalar = authoritative(docs["scalar_receipt"], "b68c3465917c42d08b49e55517a5c7c1")["result"]
    terminal = authoritative(docs["terminal_receipt"], "6508aad6e8434c7dae4294c9cd933f5a")
    independent = terminal["independent"]
    signs = independent["comparison"]
    need(scalar == docs["public_scalar"]["result"] and independent["comparison"] == docs["public_terminal"]["independent_comparison"]
         and scalar["request"] == terminal["scope"] == independent["request"] == SCOPE
         and scalar["original_local_terminal_receipt_SHA256"] == pin(files["terminal_receipt"])["SHA256"]
         and scalar["target_independent_receipt"]["SHA256"] == terminal["independent_receipt_SHA256"]
         and scalar["resumed_optimizer_journal"]["SHA256"] == terminal["journal_SHA256"]
         and scalar["continuous_step"] == "1087656.1139" and scalar["resumed_step"] == independent["actual_GPU_step"][0] == "1103606.3650"
         and independent["actual_post_step"][0] == "1103606.3651" and independent["post_clean"] is True
         and terminal["native_returned_update_ordinals"] == signs["paired_steps"] == STEPS
         and signs["paired_native_operands"] == scalar["paired_steps"] == 15 and independent["missing_updates"] == 0
         and independent["passed"] is signs["passed"] is False, "EXACT_ORIGINAL_TWO_TRAINING_AND_POST_RECEIPTS")
    cp10 = docs["original_cp10"]["checkpoint10"]
    need(cp10["global_step"] == cp10["next_data_cursor"] == scalar["first_cursor"] == 10 and
         scalar["cp10_pin"] == {"bytes": cp10["bytes"], "SHA256": cp10["checkpoint_SHA256"]} and
         docs["original_cp10"]["original_continuous_optimizer_update_pairs"] == 25 and
         docs["original_claim"]["checkpoint_steps"] == [10, 20, 25] and
         set(signs["actual_output_checkpoint_pins"]) == set(signs["native_state_matches"]) == {"20", "25"},
         "EXACT_AVAILABLE_CHECKPOINT_BOUNDARIES")
    data = docs["train_input_pin"]
    need(len(data["rows"]) == 12 and data["schema"] == "ZIMAGE_STYLE18_TRAIN_ONLY_CPU_INPUT_V1" and
         docs["original_claim"]["style18_inputs"]["SHA256"] == pin(files["train_input_pin"])["SHA256"],
         "EXACT_COMPLETE_TWELVE_TRAIN_ONLY_INPUTS")
    cp20 = signs["native_state_matches"]["20"]
    need(cp20 == {"adapter_SHA256": False, "diffusion_scheduler_SHA256": True, "integrity_SHA256": False,
                  "optimizer_SHA256": False, "rng_SHA256": True, "state_SHA256": False},
         "EXACT_KNOWN_CP20_NAMED_STATE_RELATION")
    return {"schema": "zimage.style18.native.step16_step17_historical_readback.v1",
            "admitted_original_sources": {key: pin(raw) for key, raw in files.items()},
            "recipe": {**source_recipe(files["v2_loop"]), "train_rows": 12, "seed": docs["original_claim"]["base_seed"]},
            "arms": {"continuous": scalar["continuous_step"], "restored_cp10": scalar["resumed_step"]},
            "paired_steps": 15, "readback_steps": step_window(scalar["per_step"]),
            "shared_CP10": scalar["cp10_pin"], "original_checkpoint_steps": [10, 20, 25],
            "resumed_checkpoint_steps": [20, 25], "first_recorded_loss_and_preclip_drift": 17,
            "CP20_named_value_match_flags": cp20, "earliest_parameter_or_optimizer_divergence": None,
            "state_at_after_16_before_17": None, "causal_attribution": None,
            "gpu_launches": 0, "optimizer_updates": 0, "checkpoint_payload_bytes_read": 0, "training_ready": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    value = freeze(REPO)
    raw = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
    with args.output.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(pin(raw), sort_keys=True))


if __name__ == "__main__":
    main()
