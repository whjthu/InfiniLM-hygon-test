"""Verify the production inputs and collect the actual eight-rank resume outcome."""

from hashlib import sha256
import json
from pathlib import Path

import ordered_optimizer as order
import step4_binding as step4
from resume_binding import PLAN_SHA, SOURCE_RUN, load_source_checkpoint, read_plan, require


def source_plan(run, port, file_pin):
    source = Path(SOURCE_RUN)
    original_view = source / "view/training800.jsonl"
    staged_view = run / "view/training800.jsonl"
    same_view = file_pin(original_view, 2 << 20) == file_pin(staged_view, 2 << 20)
    require(same_view, "The materialized 800-row view must equal the producer's input bytes")
    raw, _ = order.read_bound(source / "continuous-plan.json", 262144, lambda stream: stream.read(),
                              {"bytes": 5727, "SHA256": PLAN_SHA})
    plan = read_plan(raw, run, port)
    argv = plan["command"]
    argv[argv.index("--dataset") + 1] = str(staged_view)
    return plan


def witness_binding(plan, checkpoint_names):
    files, _, _, _ = step4.load_cp3_order(order, load_source_checkpoint)
    require(set(files) == checkpoint_names, "Unexpected step-3 checkpoint members")
    return dict(checkpoint=plan["checkpoint"], checkpoint_files=files)


def outcome(root, request, read, file_pin):
    require(request == step4.REQUEST, "EXACT_NEW_CP4_REQUEST")
    records, agreed = [], None
    for rank in range(8):
        folder = root / step4.WITNESS_DIR / f"rank-{rank:02d}"
        result_path = folder / "result.json"
        value = read(result_path)
        require(value["rank"] == rank and value["world_size"] == 8 and value["completed_global_step"] == 4
                and value["diagnostic_stop_requested"] is True and value["diagnostic_stop_step"] == 4
                and value["declared_observation_window_complete"] is True
                and value["native_resume_window_complete"] is False
                and [row["global_step"] for row in value["steps"]] == [4]
                and len(value["inputs"]) == len(value["outputs"]) == 4
                and value["saved_checkpoints"] == [4] and len(value["RNG_loads"]) == 1
                and value["RNG_loads"][0]["saved_equal"] is True and value["RNG_loads"][0]["global_step"] == 3,
                "EXACT_EIGHT_RANKS_ONE_NATIVE_UPDATE_AND_32_FORWARDS")
        for index, (row, expected) in enumerate(zip(value["inputs"], step4.original_rank(rank, readonly=False),
                                                    strict=True), 1):
            step4.check_input(row, expected, index)
        skip = read(folder / "native-data-skip.json")
        intent = read(folder / "update-4-intent.json")
        returned = read(folder / "update-4-return.json")
        scheduler = read(folder / "update-4-scheduler.json")
        rng = read(folder / "checkpoint-4-rng.json")
        require(skip == dict(rank=rank, skipped=12, retained=88)
                and intent["step"] == returned["step"] == scheduler["step"] == rng["step"] == 4
                and intent["before"]["finite"] is returned["after"]["finite"] is True
                and returned["after"]["SHA256"] != intent["before"]["SHA256"]
                and intent["lr"] == [step4.NATIVE_LR] and returned["applied_lr"] == step4.NATIVE_LR
                and returned["slots_advanced"] == 372 and scheduler["last_epoch"] == 4
                and scheduler["next_lr"] == step4.NEXT_LR and scheduler["nominal_max_steps"] == 25
                and returned["delta"]["changed_elements"] > 0 and 0 < returned["delta"]["l2"] < float("inf")
                and rng["rank"] == rank and len(rng["fingerprint"]["SHA256"]) == 64,
                "EXACT_NATIVE_CP4_LR_ADAMW_TOKEN_AND_RNG_RECEIPTS")
        comparison = (intent, returned, scheduler, value["steps"][0]["state"])
        if agreed is None:
            agreed = comparison
        require(comparison == agreed, "EXACT_EIGHT_RANK_STEP4_ADAMW_AND_SCHEDULER_AGREEMENT")
        records.append(dict(rank=rank, result=file_pin(result_path, 8 << 20),
                            saved_rng=file_pin(folder / "checkpoint-4-rng.json"),
                            optimizer_order=file_pin(folder / "restored-ordered-adamw.json")))
    invpath = root / "resumed-checkpoint-4-files.json"
    inventory = read(invpath)
    cp = root / "resumed/train/checkpoint-4"
    require(inventory["global_step"] == 4 and inventory["member_count"] == 14
            and set(inventory["files"]) == step4.CORE and {p.name for p in cp.iterdir()} == step4.CORE | step4.ANCILLARY,
            "EXACT_17_NEW_CP4_MEMBERS")
    return dict(request=request, rank_agreement=True, native_forwards=32, actual_optimizer_updates=1,
                checkpoint_step=4, actual_adamw_lr=step4.NATIVE_LR, state_source_inventory_SHA256=step4.INVENTORY_SHA,
                first_update_SHA256=sha256(order.wire(agreed)).hexdigest(), actual_delta_L2=agreed[1]["delta"]["l2"],
                checkpoint_inventories={"4": file_pin(invpath)},
                ancillary={name: file_pin(cp / name, 1 << 20) for name in sorted(step4.ANCILLARY)}, rank_records=records,
                independent_reload_complete=False, paired_recovery_complete=False, original_lr_step4_control_available=False,
                heldout_complete=False)
