"""Verify the production inputs and collect the actual eight-rank resume outcome."""

from hashlib import sha256
import json
from pathlib import Path

import ordered_optimizer as order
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
    files, _, _, _ = load_source_checkpoint(order)
    require(set(files) == checkpoint_names, "Unexpected step-2 checkpoint members")
    return dict(checkpoint=plan["checkpoint"], checkpoint_files=files)


def outcome(root, request, read, file_pin):
    steps = list(range(3, 26))
    saves = [10, 20, 25]
    records = []
    first_update = None
    for rank in range(8):
        folder = root / "resumed/train/minicpm-usgs-witness" / f"rank-{rank:02d}"
        result_path = folder / "result.json"
        result = read(result_path)
        require(result["rank"] == rank and result["world_size"] == 8
                and result["native_resume_window_complete"] is True
                and [row["global_step"] for row in result["steps"]] == steps
                and result["saved_checkpoints"] == saves
                and len(result["inputs"]) == len(result["outputs"]) == 92
                and len(result["RNG_loads"]) == 1 and result["RNG_loads"][0]["saved_equal"] is True,
                f"Resume rank {rank} did not complete the full native update window")
        update = read(folder / "update-3-return.json")
        require(update["step"] == 3 and update["after"]["finite"] is True
                and update["delta"]["changed_elements"] > 0 and update["delta"]["l2"] > 0,
                f"No actual positive MiniCPM update 3 on rank {rank}")
        if first_update is None:
            first_update = update
        require(first_update == update, "The eight DP ranks disagree on the first resumed update")
        records.append(dict(rank=rank, result=file_pin(result_path, 8 << 20),
                            optimizer_order=file_pin(folder / "restored-ordered-adamw.json")))
    checkpoint_records = {}
    for step in saves:
        path = root / f"resumed-checkpoint-{step}-files.json"
        inventory = read(path)
        require(inventory["global_step"] == step and inventory["member_count"] == 14,
                f"Missing full checkpoint inventory at step {step}")
        checkpoint_records[str(step)] = file_pin(path)
    return dict(request=request, native_forwards=736, actual_optimizer_updates=23,
                rank_agreement=True, first_update_SHA256=sha256(order.wire(first_update)).hexdigest(),
                checkpoint_inventories=checkpoint_records, rank_records=records,
                independent_reload_complete=False, paired_recovery_complete=False, heldout_complete=False)
