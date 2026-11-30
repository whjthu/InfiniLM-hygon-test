
BOUNDARY_FIELDS = ("adapter_SHA256", "optimizer_SHA256", "optimizer_progress_SHA256", "buffers_SHA256",
                   "modes_SHA256", "scheduler_SHA256", "rng_SHA256", "full_state_SHA256",
                   "residual_gradients_SHA256", "learning_rates")


def actual_rates(optimizer):
    rates = [group["lr"] for group in optimizer.param_groups]
    need(rates and all(type(rate) is float and rate == 1e-4 for rate in rates),
         "EXACT_ORIGINAL_APPLIED_ADAMW_LR")
    return rates


def observe_boundary(folder, mark, model, optimizer, progress, scheduler, expected_scheduler,
                     recipe, common, resume, named, deadline):
    """Snapshot the live state without restoring, sampling or changing any optimizer option."""
    need(mark in ("after16", "before17"), "EXACT_ONLY_TWO_BOUNDARY_SNAPSHOTS")
    deadline()
    native = resume.make_payload(contract=recipe, global_step=16, model=model, optimizer=optimizer,
                                 optimizer_progress=progress, scheduler=scheduler, expected_scheduler=expected_scheduler)
    saved = native["state"]
    need(resume.next_coordinate(native["metadata"]) ==
         dict(global_step=17, sample_cursor=4, sample_id=recipe["sample_order"][4], step_seed=recipe["seed"]+17),
         "EXACT_COMPLETED_16_NEXT_17_CURSOR_AND_SEED")
    need(set(named) == set(saved["trainable"]) and native["lr_scheduler"] is None,
         "EXACT_ORIGINAL_NAMED_TRAINABLES_AND_CONSTANT_LR")
    gradients = {name: p.grad for name, p in named.items()}
    stamp = dict(mark=mark, global_step_completed=16, next_global_step=17, next_data_cursor=4,
                 adapter_SHA256=native["adapter_sha256"], optimizer_SHA256=common.tree_sha256(saved["optimizer"]),
                 optimizer_progress_SHA256=common.tree_sha256(saved["optimizer_progress"]),
                 buffers_SHA256=common.tree_sha256(saved["buffers"]), modes_SHA256=common.tree_sha256(saved["modes"]),
                 scheduler_SHA256=common.tree_sha256(native["scheduler"]), rng_SHA256=common.tree_sha256(native["rng"]),
                 full_state_SHA256=common.tree_sha256(saved),
                 residual_gradients_SHA256=common.tree_sha256(common.cpu_tree(gradients)),
                 learning_rates=actual_rates(optimizer))
    path = folder / (mark + ".private.pt")
    need(not path.exists() and not path.is_symlink() and not (folder / (mark + ".json")).exists(),
         "EXACT_FIRST_PRIVATE_CAPTURE_FOR_MARK")
    resume.save_atomic(path, native)
    deadline()
    stamp["checkpoint"] = dict(bytes=path.stat().st_size, SHA256=checkpoint_sha(path))
    write(folder / (mark + ".json"), stamp)


def observe_step17(folder, optimizer, named, operands, loss, grad_norm, common):
    write(folder / "step17-preoptimizer.json", dict(global_step=17, ordinal=4, loss=loss, preclip_norm=grad_norm,
         operands_SHA256=stable(operands), applied_LR=actual_rates(optimizer),
         clipped_gradients_SHA256=common.tree_sha256(common.cpu_tree({name: p.grad for name,p in named.items()}))))
