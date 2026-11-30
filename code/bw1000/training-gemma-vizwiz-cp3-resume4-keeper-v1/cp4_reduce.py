"""Reduce eight actual CP4 training ranks without deserializing saved tensors."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp4_gate import binding_shape, HEX
from freeze_inputs import CORE, MEMBERS, LR4, LR_AFTER4, check_file, need, read


def slots(items):
    return [{key: item[key] for key in ("logical", "physical", "source_line_SHA256")} for item in items]


def verify_rank(rank, binding, files):
    report, seen, rng, update, save, pre, after = (files[key] for key in (
        "result.json", "restored-cp3.json", "restored-rng.json", "update4.json", "checkpoint-4-state.json",
        "optimizer-step-4-before.json", "optimizer-step-4-after.json"))
    expected = binding["expected_rank_state"][rank]
    need(report["request"] == seen["request"] == save["request"] == binding["request"]
         and report["world_size"] == 8 and report["rank"] == seen["rank"] == rng["rank"] == save["rank"] == rank
         and report["source_step"] == seen["source_step"] == 3 and report["global_step"] == save["global_step"] == 4
         and report["nominal_steps"] == 25 and report["optimizer_updates"] == 1
         and report["RNG_restored"] is rng["native_call_returned"] is seen["current_values_verified"] is True
         and report["actual_trainable_scope_passed"] is True
         and report["skip_batches_observed"] == seen["expected_skip"] == 12 and report["saved_checkpoints"] == [4]
         and len(report["inputs"]) == len(report["outputs"]) == 4 and
         slots(report["inputs"]) == binding["first16_by_rank"][rank][12:]
         and rng["hash"] == expected["RNG"]
         and all(seen["original_state"][key] == expected[key] for key in ("adapter", "optimizer", "scheduler")),
         "EXACT_ONE_CP4_RANK_RESTORE_SKIP_AND_FORWARD")
    need(report["update"] == update and update["native_optimizer"] == after
         and pre["global_step"] == after["global_step"] == update["step"] == 4
         and after["parameters_before_SHA256"] == pre["parameters_SHA256"] != after["parameters_after_SHA256"]
         and all(HEX.fullmatch(after[key]) for key in ("parameters_before_SHA256", "parameters_after_SHA256"))
         and len(after["counters"]) == 476 and all(x == 4 for x in after["counters"])
         and pre["learning_rates"] == after["learning_rates"] == [LR4] * len(after["learning_rates"])
         and after["learning_rates"] and pre["gradient"] == after["gradient"]
         and after["gradient"]["finite"] is True and math.isfinite(after["gradient"]["l2"]) and after["gradient"]["l2"] > 0
         and after["delta"]["changed_elements"] > 0 and math.isfinite(after["delta"]["l2"]) and after["delta"]["l2"] > 0
         and save["adapter"] != expected["adapter"]
         and all(save[key] == update["state"][key] for key in ("adapter", "optimizer", "scheduler"))
         and update["native_scheduler"]["last_epoch"] == 4 and update["native_scheduler"]["step_count"] == 5
         and update["native_scheduler"]["rates"] == [LR_AFTER4] * len(after["learning_rates"])
         and update["native_scheduler"]["state"] == save["scheduler"],
         "EXACT_RANK_LIVE_ADAMW_STATE_AND_NATIVE_SAVE")
    for row in report["inputs"]:
        need(row["optimizer_learning_rates"] == after["learning_rates"]
             and 0 < row["supervised"] <= row["effective_length"] <= row["full_length"] <= 512
             and row["reference_targets_SHA256"] == row["effective_targets_SHA256"]
             and all(HEX.fullmatch(row[key]) for key in ("reference_targets_SHA256", "selector_positions_SHA256",
                       "full_collated_labels_SHA256", "selected_forward_labels_SHA256", "full_text_and_bf16_image_SHA256")),
             "EXACT_V5_NATIVE_LABEL_ALIGNMENT_AT_STEP4")
    return {key: save[key] for key in ("adapter", "optimizer", "scheduler")}


def run(args):
    binding = binding_shape(read(args.binding, args.binding_sha, 128 << 10), args.request)
    rows, ranked, cp4 = [], [], None
    names = ("result.json", "restored-cp3.json", "restored-rng.json", "update4.json", "checkpoint-4-state.json",
             "optimizer-step-4-before.json", "optimizer-step-4-after.json")
    for rank in range(8):
        root = args.train / "resume4-witness" / f"rank-{rank:02d}"
        collected = {}
        row = dict(rank=rank, status="missing", restored_RNG_witness=(root / names[2]).is_file(),
                   adamw_return_witness=(root / names[-1]).is_file(), saved_witness=(root / names[4]).is_file())
        try:
            for name in names:
                pin, data = check_file(root / name, 512 << 10, retain=True)
                collected[name] = json.loads(data)
                row.setdefault("files", {})[name] = pin
            ranked.append(verify_rank(rank, binding, collected))
            row.update(status="complete", actual_forward_occurrences=4)
        except (KeyError, TypeError, ValueError, OSError) as error:
            row.update(error_type=type(error).__name__, error_SHA256=sha256(str(error).encode()).hexdigest())
        rows.append(row)
    passed = len(ranked) == 8 and all(result == ranked[0] for result in ranked)
    if passed:
        try:
            root = args.train / "checkpoint-4"
            members = {p.name for p in root.iterdir()}
            need(CORE <= members <= MEMBERS and {p.name for p in args.train.glob("checkpoint-*")} == {"checkpoint-4"},
                 "EXACT_CHANNEL_CP4_MEMBER_SET")
            cp4 = {name: check_file(root / name, 256 << 20)[0] for name in sorted(members)}
            state = read(root / "trainer_state.json", cp4["trainer_state.json"])
            need((state["global_step"], state["max_steps"], state["epoch"]) == (4, 25, .16), "EXACT_DURABLE_CP4_CURSOR")
        except (ValueError, OSError, KeyError, TypeError) as error:
            return dict(request=args.request, planned_ranks=8, planned_forward_occurrences=32, planned_optimizer_boundaries=1,
                        ranks=rows, actual_updates=1, native_training_contract_passed=False,
                        checkpoint_error_SHA256=sha256(str(error).encode()).hexdigest())
    return dict(request=args.request, planned_ranks=8, planned_forward_occurrences=32, planned_optimizer_boundaries=1,
                ranks=rows, actual_updates=1 if passed else None,
                native_training_contract_passed=passed and cp4 is not None, CP4_files=cp4,
                independent_CPU_deserialization_required=True, formal_domain_credit=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "binding", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--binding-sha", required=True)
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    result = run(args)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    raise SystemExit(0 if result["native_training_contract_passed"] else 2)
