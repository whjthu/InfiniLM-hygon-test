"""Bind original CP2 and the two archived CPU witnesses to the native next 32 slots."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import order

WORK = order.RUN
SOURCE_ROW = (order.R / "incoming/training-minicpm-off-supervision-09f68b2e57b14943a4ac68e0e0caf2a9"
              / "outputs/training-minicpm-off-supervision-09f68b2e57b14943a4ac68e0e0caf2a9")
SOURCE_SHA = "b4a1dca96c64e14441a0fff69b712482e332452af5a081fbb35300245ad9aa98"
LEDGER_SHA = "ec0de6e90ade34a37fd418f95de0ad73864bd3772bc985e757430088ce974432"
PROVIDER_SHA = "adf14ae76ef59d22a733e6b08d92b36c780536a716f89bf9d92bd75d6d9d6c22"
ORDER = order.R / "results/training-minicpm-off-cp2-order-155bcec83ed742c281824998e3f9607b"
ORDER_SHA = "99a963affdbf4bf2aa7b57ee4d9dcc4d6738c2520714782376bfa3bb8c596f21"
LABEL = "training-minicpm-off-native-cp3-"


def need(ok, code):
    if not ok:
        raise ValueError(code)


def scopes(spec):
    request = spec["request"]
    need(re.fullmatch("[0-9a-f]{32}", request) and request not in
         {order.OFF_REQUEST, "155bcec83ed742c281824998e3f9607b", "09f68b2e57b14943a4ac68e0e0caf2a9"}
         and spec["label"] == LABEL + request[:12] and spec["parent"] == "1103606"
         and spec["node"] == "f13r1n19" and type(spec["port"]) is int and 1024 < spec["port"] < 65536
         and spec["port"] != 29929, "NEW_EXACT_CP3_SCOPE")
    return spec


def assemble(ranks, rows):
    need(len(ranks) == 8 and len(rows) == 64, "EIGHT_AND_SIXTY_FOUR_PRIOR_ROWS")
    signatures = {}
    all_physical = set()
    plan = []
    for rank, proof in enumerate(ranks):
        need(proof["rank"] == rank and len(proof["slots"]) == 12, "ACTUAL_5356_RANK_TWELVE")
        tail = []
        for i, item in enumerate(proof["slots"]):
            source, physical, logical = (item[k] for k in ("source_ordinal", "physical", "logical"))
            need(type(source) is type(physical) is type(logical) is int and 0 <= logical < 800
                 and 0 <= physical < 800 and source == physical % 6 + 1 and physical not in all_physical
                 and order.HEX.fullmatch(item["typed_SHA256"]), "EXACT_TYPED_PHYSICAL_OCCURRENCE")
            all_physical.add(physical)
            if i < 8:
                row = rows[rank * 8 + i]
                need((row["rank"], row["micro"], row["physical"], row["source_ordinal"]) ==
                     (rank, i + 1, physical, source) and row["state"] == "observed", "5356_AND_5471_SAME_OCCURRENCE")
                e, c, t = (row[k] for k in ("encode", "collate", "trainer"))
                sig = (t["input_length"], t["shifted_supervised"], t["original_coordinate_positions_SHA256"])
                need(t["logits_to_keep_effective"] is False and t["original_positions_preserved"] is True
                     and t["causal_targets_preserved"] is True and order.HEX.fullmatch(sig[2])
                     and all(stage["input_length"] == sig[0] and stage["shifted_supervised"] == sig[1]
                             and stage["effective_positions_SHA256"] == sig[2] for stage in (e, c))
                     and (row["historic_GPU"]["length"], row["historic_GPU"]["shifted_supervised"]) == sig[:2]
                     and row["historic_GPU"]["effective_positions_SHA256"] is None,
                     "QUALIFIED_NATIVE_SUPERVISION_AND_UNKNOWN_HISTORICAL_POSITIONS")
                need(signatures.setdefault(source, sig) == sig, "SIX_SOURCE_SIGNATURES_REPEAT_STABLY")
            else:
                tail.append(dict(slot=i-7, source=source, logical=logical, physical=physical,
                                 typed_SHA256=item["typed_SHA256"]))
        plan.append(tail)
    need(len(all_physical) == 96 and set(signatures) == set(range(1, 7))
         and len({x[0] for x in signatures.values()}) == 6, "SIX_DISTINCT_WIDTHS_AND_NINETY_SIX_OCCURRENCES")
    for tail in plan:
        for item in tail:
            width, count, mask = signatures[item["source"]]
            item.update(width=width, supervised=count, CPU_positions_SHA256=mask)
    return plan


def handoff():
    _, command, cursor = order.original_ingress()
    need(cursor["epoch_index"] == 0 and cursor["microbatches_to_skip"] == 8, "CP2_SKIP_EIGHT")
    result = json.loads(order.read(ORDER / "result.json", ORDER_SHA, exact=1681))
    need(result["passed"] is True and result["reconstructed_prefix"] == 64 and result["next_native_loader_slots"] == 32
         and result["observed_ranks"] == 8 and result["step"] == "1103606.5356", "EXACT_5356_ACTUAL_CPU")
    ranks = [json.loads(order.read(ORDER / f"rank-{i}.private.json", pin, 8192))
             for i, pin in enumerate(result["rank_private_SHA256"])]
    summary = json.loads(order.read(SOURCE_ROW / "result.json", SOURCE_SHA, 32768))
    need(summary["request"] == "09f68b2e57b14943a4ac68e0e0caf2a9" and summary["step"] == "1103606.5471"
         and summary["passed"] is True and summary["planned"] == summary["observed"] == 64
         and summary["errors"] == summary["missing"] == summary["actual_GPU"] == summary["model_forward"] == 0
         and summary["private_denominator_SHA256"] == LEDGER_SHA and summary["current_provider_SHA256"] == PROVIDER_SHA,
         "EXACT_5471_ACTUAL_CPU")
    expected_options = {"loss_scale": "default+ignore_empty_think", "template": "minicpmv4_6",
                        "truncation_strategy": "delete", "tuner_backend": "peft", "use_logits_to_keep": None}
    need(summary["original_saved_argument_fields"] ==
         {name: {"present": True, "value": val} for name, val in expected_options.items()}
         and summary["current_options"] == {"forward_has_logits_to_keep": False, "loss_scale": expected_options["loss_scale"],
                                            "template": "minicpmv4_6", "use_logits_to_keep": None},
         "TARGET_5471_PROVIDER_OPTION_COMPARISON")
    rows = json.loads(order.read(SOURCE_ROW / "64-slots.private.json", LEDGER_SHA, 256 << 10))
    return command, assemble(ranks, rows)


def command_plan(original, run, port, source_plan=None):
    argv = original.copy()
    need(argv[0] == str(WORK / "framework/vlm/runtime/swift_entry.py") and argv[1] == "sft",
         "EXACT_ORIGINAL_SWIFT_COMMAND")
    def set_value(flag, old, new):
        need(argv.count(flag) == 1 and argv[argv.index(flag)+1] == old, "EXACT_ORIGINAL_ARGUMENT_" + flag)
        argv[argv.index(flag)+1] = new
    argv[0] = str(run / "framework/vlm/runtime/swift_entry.py")
    set_value("--output_dir", str(WORK / "continuous/train"), str(run / "resumed/train"))
    set_value("--external_plugins", str(WORK / "src/off_callback.py"), str(run / "src/cp3_callback.py"))
    set_value("--callbacks", "minicpm_off_two_updates", "minicpm_off_native_cp3")
    for key, expected in {"--max_steps": "25", "--warmup_steps": "5", "--dataset": str(order.VIEW),
                          "--dataloader_num_workers": "4", "--attn_impl": "sdpa",
                          "--per_device_train_batch_size": "1", "--gradient_accumulation_steps": "4"}.items():
        need(argv.count(key) == 1 and argv[argv.index(key)+1] == expected, "EXACT_UNCHANGED_RECIPE_" + key)
    need("--resume_from_checkpoint" not in argv and "--ignore_data_skip" not in argv
         and "--resume_only_model" not in argv, "EXACT_ORIGINAL_RESUME_FLAGS")
    argv += ["--resume_from_checkpoint", str(order.CP2), "--ignore_data_skip", "false", "--resume_only_model", "false"]
    env = (source_plan or {})["environment_overrides"].copy()
    need(env["NPROC_PER_NODE"] == "8" and env["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
         and "MASTER_PORT" in env, "ORIGINAL_EIGHT_NATIVE_WORKERS")
    env["MASTER_PORT"] = str(port)
    return dict(command=argv, environment_overrides=env, planned_optimizer_updates=1,
                nominal_max_steps=25, planned_native_forwards=32, original_CP2=str(order.CP2))


def positive_rates(saved, live):
    need(type(saved) is list and bool(saved) and saved == live
         and all(type(x) is float and math.isfinite(x) and x > 0 for x in live), "CP3_EXACT_POSITIVE_LR")


def source_mask(labels):
    values = labels[0].detach().cpu().tolist()
    indices = [index for index in range(1, len(values)) if values[index] != -100]
    return len(indices), sha256(order.wire(indices)).hexdigest()
