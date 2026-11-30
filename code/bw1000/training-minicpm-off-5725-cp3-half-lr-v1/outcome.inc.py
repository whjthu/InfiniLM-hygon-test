def outcome(root, request, read, file_pin):
    """Keep all original rank slots and independently comparable native update evidence."""
    active = "resumed/train/minicpm-usgs-witness"
    records = []
    first = None
    for rank in range(8):
        folder = root / active / f"rank-{rank:02d}"
        result_path = folder / "result.json"
        result = read(result_path)
        require(result["rank"] == rank and result["world_size"] == 8
                and result["completed_global_step"] == 3 and result["native_resume_window_complete"] is False
                and result["declared_observation_window_complete"] is True
                and result["diagnostic_stop_step"] == 3 and result["diagnostic_stop_requested"] is True
                and [row["global_step"] for row in result["steps"]] == [3]
                and result["saved_checkpoints"] == [3]
                and len(result["inputs"]) == len(result["outputs"]) == 4
                and len(result["RNG_loads"]) == 1 and result["RNG_loads"][0]["saved_equal"] is True,
                f"Incomplete bounded positive MiniCPM rank {rank}")
        skipped = read(folder / "native-data-skip.json")
        require(skipped == dict(rank=rank, skipped=8, retained=92), "Incorrect native original resumed iterator")
        intent = read(folder / "update-3-intent.json")
        returned = read(folder / "update-3-return.json")
        lr = read(folder / "update-3-ordered-lr.json")
        require(intent["step"] == returned["step"] == lr["applied_update"] == 3
                and intent["before"]["SHA256"] == BASELINE_BEFORE
                and intent["lr"] == [2e-5] and intent["restored_control_lr"] == [4e-5]
                and lr["source_step"] == 2 and lr["original_restored_lr"] == 4e-5 and lr["actual_adamw_lr"] == 2e-5
                and lr["restored_before_scheduler"] is True
                and lr["scheduler_last_epoch_before"] == 2 and lr["scheduler_last_epoch_after"] == 3
                and lr["initial_lr"] == 1e-4 and lr["scheduler_base_lrs"] == [1e-4]
                and lr["named_slots"] == 372 and lr["optimizer_groups"] == 1
                and returned["after"]["finite"] is True and returned["after"]["SHA256"] != BASELINE_BEFORE
                and returned["delta"]["changed_elements"] > 0 and 0 < returned["delta"]["l2"] < float("inf"),
                f"Wrong half-LR experiment evidence on rank {rank}")
        both = (intent, returned, lr)
        if first is None:
            first = both
        require(first == both, "The eight DP ranks disagree at the real half-LR update")
        records.append(dict(rank=rank, result=file_pin(result_path, 8 << 20),
                            ordered_lr=file_pin(folder / "update-3-ordered-lr.json"),
                            optimizer_order=file_pin(folder / "restored-ordered-adamw.json")))
    invpath = root / "resumed-checkpoint-3-files.json"
    inventory = read(invpath)
    checkpoint = root / "resumed/train/checkpoint-3"
    ancillary = {"README.md", "additional_config.json", "training_args.bin"}
    require(inventory["global_step"] == 3 and inventory["member_count"] == len(inventory["files"]) == 14
            and not set(inventory["files"]) & ancillary and
            {path.name for path in checkpoint.iterdir()} == set(inventory["files"]) | ancillary,
            "The native CP3 must contain all 14 state and three ancillary files")
    delta = first[1]["delta"]["l2"]
    return dict(request=request, actual_optimizer_updates=1, native_forwards=32, checkpoint_step=3,
                rank_agreement=True, first_update_SHA256=sha256(order.wire(first)).hexdigest(),
                checkpoint_inventories={"3": file_pin(invpath)},
                ancillary={name: file_pin(checkpoint / name, 1 << 20) for name in sorted(ancillary)},
                rank_records=records, actual_adamw_lr=2e-5,
                archive_control_SHA256=BASELINE_ARCHIVE_SHA, archive_control_delta_L2=BASELINE_DELTA,
                actual_delta_L2=delta, delta_L2_over_archived_control=delta / BASELINE_DELTA,
                independent_reload_complete=False, paired_recovery_complete=False, heldout_complete=False)
