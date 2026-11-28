"""Runtime source, checkpoint and rank guards for the rendered native owner."""
import json
import math
import os
from pathlib import Path

import contract
import order


def plan_from_original(original_command, run, port):
    raw = json.loads(order.read(order.RUN / "asset-stage-complete.json", order.STAGE_PIN))
    stage = json.loads(order.read(order.RUN / "asset-stage-record.json", raw["stage"]["SHA256"],
                                  exact=raw["stage"]["bytes"]))
    plan = json.loads(order.read(order.RUN / "continuous-plan.json", stage["plan"]["SHA256"],
                                 exact=stage["plan"]["bytes"]))
    contract.need(plan["command"] == original_command, "CP3_EXACT_ORIGINAL_4484_COMMAND")
    return contract.command_plan(original_command, run, port, plan)


def verify_checkpoint():
    inventory = json.loads(order.read(order.RUN / "continuous-checkpoint-2-files.json", order.INVENTORY_PIN))
    files = inventory["files"]
    names = {"trainer_state.json", "args.json", "adapter_model.safetensors", "adapter_config.json",
             "optimizer.pt", "scheduler.pt", *(f"rng_state_{i}.pth" for i in range(8))}
    ancillary = {
        'README.md': (5382, '5da801cc043766b9a07ce20979e58979df586db31bc57543fa69ad004b2cea44'),
        'additional_config.json': (67, 'c7799462ebedae6557ffad31566029e2d2f958b7b40e46e972cf901bcaf45733'),
        'training_args.bin': (6865, 'bdd2fa5efd8e8a429aafa2d70ef730ef019bc1e7fb42b27e4e33378b438da30f'),
    }
    contract.need(inventory["global_step"] == 2 and inventory["member_count"] == 14
                  and set(files) == names and {p.name for p in order.CP2.iterdir()} == names | set(ancillary),
                  "CP3_EXACT_NATIVE_CHECKPOINT_DIRECTORY")
    for name, (extent, digest) in ancillary.items():
        order.read(order.CP2 / name, digest, 1 << 20, exact=extent)
    total = 0
    for name, pin in files.items():
        total += pin["bytes"]
        order.read(order.CP2 / name, pin["SHA256"], 256 << 20, exact=pin["bytes"])
    contract.need(total <= 512 << 20, "CP3_BOUNDED_ORIGINAL_CHECKPOINT")
    return files


def resume_config(run):
    path = run / "resume-binding.json"
    binding = json.loads(path.read_bytes())
    contract.need(binding["checkpoint"] == str(order.CP2)
                  and binding["slots"] == str(run / "expected-slots.private.json"), "CP3_EXACT_PRIVATE_BINDING_PATH")
    return binding


def compare_model_identity(pins):
    for name, pin in pins.items():
        path = order.MODEL / name
        state = path.lstat()
        fields = [state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns]
        contract.need(path.resolve(strict=True) == path and state.st_size == pin["bytes"]
                      and fields == pin["identity"][1:], "CP3_ORIGINAL_MODEL_FILE_LIFETIME")
        if name != "model.safetensors":
            order.read(path, pin["SHA256"], 32 << 20, exact=pin["bytes"])


def source_and_data(run, config, file_pin, read, checked_record):
    stage = checked_record(config["asset_stage"], run)
    contract.need(stage["state"] == "OFF_CP2_TO_CP3_STAGED" and stage["request"] == config["request"]
                  and (stage["parent"], stage["node"], stage["port"]) == (config["parent"], config["node"], config["port"]),
                  "CP3_SAME_ACTUAL_STAGE_AND_WORKER")
    for path in (order.RUN, order.CP2, order.CPU6, order.TRAIN, contract.ORDER, contract.SOURCE_ROW,
                 run/"src", run/"framework"):
        contract.need(os.statvfs(path).f_flag & os.ST_RDONLY, "CP3_EXACT_ORIGINAL_AND_SOURCE_READONLY")
    command, slots = contract.handoff()
    records = {}
    for name, pin in stage["source_members"].items():
        file = Path(name)
        contract.need(not file.is_absolute() and ".." not in file.parts and file_pin(run/file, 2 << 20) == pin,
                      "CP3_PUBLISHED_RUNTIME_SOURCE_MEMBER")
        records[name] = pin["SHA256"]
    contract.need("src/cp3_callback.py" in records and "src/cp3_run.py" in records and "src/contract.py" in records,
                  "CP3_REAL_CALLBACK_SOURCE_CLOSURE")
    expected = {"request": stage["request"], "ranks": slots}
    contract.need(checked_record(stage["slots"], run) == expected, "CP3_REAL_PRIVATE_32_SLOT_PLAN")
    bound = checked_record(stage["resume"], run)
    contract.need(bound == resume_config(run) and bound["slots_SHA256"] == stage["slots"]["SHA256"]
                  and bound["checkpoint_files"] == verify_checkpoint()
                  and bound["request"] == stage["request"], "CP3_FROZEN_FULL_STATE_CHECKPOINT_AND_32_SLOTS")
    compare_model_identity(stage["model_files"])
    result = checked_record(stage["plan"], run)
    contract.need(result == plan_from_original(command, run, config["port"]), "CP3_EXACT_NATIVE_RESUME_PLAN")
    return result


def audit_run(run, request, read, file_pin):
    root = run / "resumed/train/minicpm-usgs-witness"
    records = [read(root / f"rank-{rank:02d}" / "result.json") for rank in range(8)]
    plan = read(run / "expected-slots.private.json")
    contract.need(plan["request"] == request, "CP3_ACTUAL_RESULT_SCOPE")
    for rank, row in enumerate(records):
        contract.need(row["rank"] == rank and row["request"] == request and row["world_size"] == 8
                      and row["completed_global_step"] == 3 and row["saved_checkpoints"] == [3]
                      and row["native_resume_window_complete"] is True
                      and len(row["RNG_loads"]) == 1 and row["RNG_loads"][0]["saved_equal"] is True
                      and len(row["inputs"]) == len(row["outputs"]) == 4
                      and [i["global_step"] for i in row["inputs"]] == [2]*4
                      and all(math.isfinite(item["loss_scalar"]) for item in row["outputs"])
                      and len(row["steps"]) == 1 and row["steps"][0]["global_step"] == 3
                      and row["optimizer"]["steps"] == [2,3] and row["optimizer"]["parameter_delta"]["changed_elements"] > 0
                      and row["historical_GPU_positions_verified"] is False, "CP3_ALL_EIGHT_NATIVE_RANKS_AND_ORDINALS")
        for i, slot in enumerate(plan["ranks"][rank], 1):
            actual = read(root / f"rank-{rank:02d}" / f"actual-input-{i}.json")
            contract.need(actual["slot"] == i and actual["width"] == slot["width"]
                          and actual["shifted_supervised"] == slot["supervised"] and actual["logical"] == slot["logical"],
                          "CP3_EXACT_32_ACTUAL_MODEL_INPUT_RECEIPTS")
    first = records[0]
    contract.need(all(row["optimizer"] == first["optimizer"] and row["steps"] == first["steps"] for row in records),
                  "CP3_EXACT_ALL_RANK_UPDATE_AND_CHECKPOINT_VALUE_AGREEMENT")
    inventory = run / "resumed-checkpoint-3-files.json"
    return dict(request=request, actual_optimizer_updates=1, native_forwards=32, planned_native_forwards=32,
                same_update_on_all_ranks=True, historical_GPU_positions_verified=False,
                checkpoint_inventory=file_pin(inventory), adapter=first["steps"][0]["state"]["adapter"],
                optimizer=first["steps"][0]["state"]["optimizer"], scheduler=first["steps"][0]["state"]["scheduler"],
                independent_CPU_reload_required=True)
