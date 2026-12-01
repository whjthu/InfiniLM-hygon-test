"""Freeze the original VizWiz CP4 with verified epoch-0 slots 16 through 19."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from types import ModuleType


R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
OLD = "1244186b456f476fb50a06dfebafc6d6"
GPU, POST, CPU = "1103606.6409", "1103606.6411", "1103606.6412"
RUN = R / "results" / ("training-gemma-vizwiz-cp3-resume4-" + OLD)
AUDIT = R / "results" / ("training-gemma-vizwiz-cp4-utc-continuation-" + OLD)
PARENT_BINDING = R / "results" / ("vizwiz-cp3-resume4-inputs-" + OLD) / "binding.json"
INPUT_SHA = "6b6a0d3d9dfb715c5b3348c6b367702f6cdb3117ba215c51a0a2eb4e54aa751a"
REDUCTION_SHA = "440cc2d99983220ace2fe9d0a7e4d6e5b3a577a5771288e114a2404f07b62bd5"
TERMINAL_SHA = "c20c6c94c79657fff2a0b1b7ed5e2cb03acb747fa29baf628bdd4e73aefa557d"
STDOUT_SHA = "8e5f07210f55f5e44e69b173ec391c1a511908a1cd5291c5ad3739855b4ee476"
INVENTORY_SHA = "8627d488079672f46a0f3567c0d9985a2075b8cabd0259ba63d2894bbdbf1013"
ARCHIVE_SHA = "137e8b86eea13396debbe7f9e688a17fe0ebba65a2bf90f3ba92333d2b73b6b0"
CP4_RUNTIME_SHA = "4d31765d089c99efd08620e516905c2740816c9761fafa1a0d93ca508b19c5a6"
RANKS, SKIP, WINDOW = 8, 16, 4
STEP, NOMINAL = 5, 25
LR5 = 9.619397662556435e-05
LR_AFTER5 = 9.330127018922194e-05
KEYS = ("logical", "physical", "source_line_SHA256")
STATE = ("adapter", "optimizer", "scheduler")
HEX = re.compile("[0-9a-f]{64}").fullmatch


def need(ok, message):
    if not ok:
        raise ValueError(message)


def wire(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def helper(runtime):
    raw = (runtime / "SOURCE_FILES.json").read_bytes()
    need(sha256(raw).hexdigest() == CP4_RUNTIME_SHA, "EXACT_CP4_RUNTIME_MANIFEST")
    pin = json.loads(raw)["compute/freeze_inputs.py"]
    path = runtime / "compute/freeze_inputs.py"
    need(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size == pin["bytes"],
         "EXACT_CANONICAL_CP4_FREEZER")
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == pin["SHA256"], "EXACT_CP4_FREEZER_SOURCE")
    module = ModuleType("frozen_cp4_inputs")
    exec(compile(raw, str(path), "exec"), vars(module))
    return module


def next_slots(original_order, prior_binding, freeze):
    first16 = freeze.order(original_order)
    physical = original_order["logical_to_physical"]
    hashes = original_order["physical_source_line_SHA256"]
    matrix = original_order["all_logical_by_rank"]
    need(prior_binding["first16_by_rank"] == first16 and prior_binding["logical_to_physical"] == physical,
         "EXACT_ORIGINAL_CP4_CURSOR_PREFIX")
    prefixes = [[dict(logical=i, physical=physical[i], source_line_SHA256=hashes[physical[i]])
                 for i in row[:SKIP + WINDOW]] for row in matrix]
    need(all(rows[:SKIP] == first16[rank] for rank, rows in enumerate(prefixes)) and
         len({item["physical"] for rows in prefixes for item in rows[SKIP:]}) == 32,
         "EXACT_32_DISTINCT_PHYSICAL_EXPOSURES_AFTER_128")
    return prefixes


def rank_state(rank, data, prefix):
    saved, result = data["checkpoint-4-state.json"], data["result.json"]
    update = result["update"]
    actual = [{k: item[k] for k in KEYS} for item in result["inputs"]]
    native = update["native_optimizer"]
    schedule = update["native_scheduler"]
    expected_rate = native["learning_rates"]
    need(saved["request"] == result["request"] == OLD and saved["rank"] == result["rank"] == rank
         and saved["global_step"] == result["global_step"] == update["step"] == 4
         and result["source_step"] == 3 and result["world_size"] == 8 and result["nominal_steps"] == 25
         and result["skip_batches_observed"] == 12 and result["saved_checkpoints"] == [4]
         and result["RNG_restored"] is result["actual_trainable_scope_passed"] is True
         and result["optimizer_updates"] == 1 and len(result["outputs"]) == WINDOW
         and actual == prefix[12:16] and expected_rate and all(lr == 9.829629131445342e-05 for lr in expected_rate)
         and native["counters"] == [4] * 476 and native["delta"]["changed_elements"] > 0
         and schedule["last_epoch"] == 4 and schedule["step_count"] == 5
         and schedule["rates"] == [LR5] * len(expected_rate)
         and all(saved[k] == update["state"][k] for k in STATE) and saved["scheduler"] == schedule["state"],
         "EXACT_6409_RANK_CP4_AND_NEXT_NATIVE_RATE")
    return {key: saved[key] for key in (*STATE, "RNG")}


def freeze_inputs(freeze, request, archive):
    need(re.fullmatch("[a-f0-9]{32}", request) and request not in {OLD, freeze.ORIGINAL, freeze.ARROW_REQUEST,
         "de21372a1225462a819dd12112c37449", "5dfbc9ab56a147d8bfa6456db95c1c3f"}, "EXACT_NEW_CP5_REQUEST")
    authority = freeze.read(archive, ARCHIVE_SHA, 64 << 10)["gemma"]
    observed = freeze.read(AUDIT / "keeper-independent-terminal.json", TERMINAL_SHA, 128 << 10)
    [pre, gpu, post] = authority["native_accounting"]
    [cpu] = authority["independent_CPU_accounting"]
    need([gpu[0], post[0], cpu[0]] == [GPU, POST, CPU]
         and all(row[2:4] == ["COMPLETED", "0:0"] and row[5] == "f13r1n12" for row in (pre, gpu, post, cpu))
         and observed["request"] == OLD and observed["independent_post_clear"] is True
         and observed["native_training_contract_passed"] is True
         and observed["resume4_inputs_SHA256"] == INPUT_SHA
         and observed["exact_accounting"]["gpu"] == gpu and observed["exact_accounting"]["post"] == post,
         "EXACT_AUTHENTICATED_6409_AND_INDEPENDENT_POST_CPU_TERMINALS")
    stdout = freeze.check_file(AUDIT / "independent-cp4-cpu.stdout", 128 << 10, STDOUT_SHA, retain=True)[1]
    opened = json.loads(stdout.splitlines()[-1])
    pins = opened["CP4_pins"]
    need(opened["request"] == OLD and opened["step"] == CPU and opened["gpu"] == GPU and opened["post"] == POST
         and opened["rank_count"] == RANKS and opened["forwards"] == 32 and opened["optimizer_updates"] == 1
         and opened["independent_CPU_checkpoint_verified"] is True and opened["device_rng_applied_by_reader"] is False
         and set(pins) == freeze.MEMBERS and sha256(wire(pins)).hexdigest() == INVENTORY_SHA,
         "EXACT_ORIGINAL_6412_REOPEN_AND_17_MEMBER_INVENTORY")
    reduction = freeze.read(RUN / "terminal-reduction.json", REDUCTION_SHA, 2 << 20)
    need(reduction["request"] == OLD and reduction["native_training_contract_passed"] is True
         and reduction["planned_ranks"] == RANKS and reduction["planned_forward_occurrences"] == 32
         and reduction["actual_updates"] == 1 and reduction["CP4_files"] == pins
         and len(reduction["ranks"]) == RANKS, "EXACT_ACTUAL_OWNER_REDUCTION_LINK")
    train = RUN / "native/train"
    checkpoint = train / "checkpoint-4"
    need({entry.name for entry in checkpoint.iterdir()} == freeze.MEMBERS, "EXACT_NO_ADDED_OR_MISSING_CP4_MEMBERS")
    for name, pin in pins.items():
        freeze.check_file(checkpoint / name, 256 << 20, pin)
    state = freeze.read(checkpoint / "trainer_state.json", pins["trainer_state.json"])
    args = freeze.read(checkpoint / "args.json", pins["args.json"])
    need((state["global_step"], state["max_steps"], state["epoch"], state["train_batch_size"]) == (4, 25, .16, 1)
         and (args["max_steps"], args["per_device_train_batch_size"], args["gradient_accumulation_steps"]) == (25, 1, 4)
         and args["resume_only_model"] is args["ignore_data_skip"] is False,
         "EXACT_MID_EPOCH_CP4_CURSOR")
    prior = freeze.read(PARENT_BINDING, INPUT_SHA)
    new_order = freeze.read(freeze.ARROW, freeze.ARROW_SHA)
    need(prior["request"] == OLD and prior["skipped_per_rank"] == 12 and prior["new_per_rank"] == WINDOW,
         "EXACT_PRIOR_CP4_SCOPE")
    prefixes = next_slots(new_order, prior, freeze)
    ranked = []
    for rank, report in enumerate(reduction["ranks"]):
        need(report["rank"] == rank and report["status"] == "complete"
             and report["actual_forward_occurrences"] == WINDOW, "EXACT_EIGHT_OWNER_RANKS")
        base = train / "resume4-witness" / f"rank-{rank:02d}"
        data = {name: freeze.read(base / name, report["files"][name], 512 << 10)
                for name in ("checkpoint-4-state.json", "result.json")}
        ranked.append(rank_state(rank, data, prefixes[rank]))
    need(all(all(value[key] == ranked[0][key] for key in STATE) for value in ranked),
         "EXACT_ALL_EIGHT_CP4_ADAPTER_ADAMW_SCHEDULER_VALUES")
    return dict(schema="vizwiz-native-cp4-resume5-inputs-v1", request=request, original_request=OLD,
                original_CP4_reader_stdout_SHA256=STDOUT_SHA, original_CP4_inventory_SHA256=INVENTORY_SHA,
                checkpoint=str(checkpoint), files=pins, arrow_SHA256=freeze.ARROW_SHA,
                first20_by_rank=prefixes, logical_to_physical=new_order["logical_to_physical"],
                expected_rank_state=ranked, nominal_steps=NOMINAL, planned_actual_updates=1,
                skipped_per_rank=SKIP, new_per_rank=WINDOW, training_READY=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--write-once", action="store_true")
    args = parser.parse_args()
    binding = freeze_inputs(helper(args.runtime), args.request, args.archive)
    path = R / "results" / ("vizwiz-cp4-resume5-inputs-" + args.request) / "binding.json"
    raw = wire(binding) + b"\n"
    if args.write_once:
        path.parent.mkdir(mode=0o700)
        with path.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    print(json.dumps(dict(request=args.request, output=str(path), wrote_binding=args.write_once,
                          bytes=len(raw), binding_SHA256=sha256(raw).hexdigest(), CP4_members=17,
                          historical_slots=128, new_slots=32, training_READY=False, actual_GPU=0),
                     sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
