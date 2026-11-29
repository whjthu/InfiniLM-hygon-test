"""Observe native full-state MiniCPM resume and steps 3 through 25."""

from hashlib import sha256
from pathlib import Path

from accelerate.optimizer import AcceleratedOptimizer
from minicpm_usgs_witness import (
    TRAINER_SHA256, TreasuryBase, TreasuryResumeWitness, callbacks_map, cpu,
    fingerprint, require, torch, trainer_module,
)
import ordered_optimizer as order
from resume_binding import CALLBACK, CHECKPOINT, load_source_checkpoint, verify_live_optimizer
from vlm.runtime.first_update_audit import parameter_delta


class OffResumeWitness(TreasuryResumeWitness):
    def __init__(self, owner, *args, **kwargs):
        self.owner = owner
        super().__init__(*args, **kwargs)

    def before(self, module, args, kwargs):
        require(self.owner.skip_seen, "Model forward entered before native data cursor restoration")
        super().before(module, args, kwargs)


class OffResume(TreasuryBase):
    def on_train_begin(self, args, state, control, **kw):
        _, named = self.setup(args, state, kw, 2)
        require(sha256(Path(trainer_module.__file__).read_bytes()).hexdigest() == TRAINER_SHA256,
                "Unexpected native Trainer implementation")
        require(Path(args.resume_from_checkpoint) == Path(CHECKPOINT)
                and args.resume_only_model is False and args.ignore_data_skip is False
                and args.gradient_accumulation_steps == 4 and args.dataloader_num_workers == 4,
                "Expected the original native full-state resume recipe")
        optimizer = self.trainer.optimizer
        self.optimizer = optimizer.optimizer if type(optimizer) is AcceleratedOptimizer else optimizer
        require(type(self.optimizer) is torch.optim.AdamW, "Native resume did not restore AdamW")
        self.named = dict(named)
        pins, groups, moments, proof = load_source_checkpoint(order)
        require(self.config["checkpoint"] == str(CHECKPOINT) and self.config["checkpoint_files"] == pins,
                "Launch binding does not name the original complete step-2 checkpoint")
        verify_live_optimizer(order, self.optimizer, self.model, groups, moments, torch)

        loader = kw["train_dataloader"]
        self.skip_seen = False
        self.witness = OffResumeWitness(
            self, self.trainer, self.model, loader, self.root, str(CHECKPOINT), pins,
            rank=self.rank, world_size=8, checkpoint_step=2, max_steps=25,
            epoch=self.epoch, deadline=self.deadline, max_seconds=self.maximum,
            device_rng=torch.cuda.get_rng_state_all, allow_mid_epoch=True,
        )
        require(self.witness.plan["expected_batches_to_skip_in_resumed_epoch"] == 8
                and self.witness.planned_inputs == 92 and self.witness.expected_saved == [10, 20, 25],
                "Unexpected native continuation cursor or checkpoint cadence")
        self.witness.write("restored-ordered-adamw.json", dict(
            source_request=proof["request"], rank=self.rank, step=2,
            ordered_groups_SHA256=proof["ordered_groups_SHA256"],
            ordered_step2_moments_SHA256=proof["ordered_step2_moments_SHA256"],
            live_named_slots=len(self.named),
        ))
        self.original_skip = trainer_module.skip_first_batches

        def observed_skip(original, count):
            self.check_time()
            require(not self.skip_seen and original is loader and count == 8,
                    "Native resume did not skip the expected eight batches")
            remaining = self.original_skip(original, count)
            require(len(remaining) == 92, "Native resume retained the wrong number of batches")
            self.witness.write("native-data-skip.json", dict(rank=self.rank, skipped=count, retained=len(remaining)))
            self.skip_seen = True
            return remaining

        self.observed_skip = observed_skip
        trainer_module.skip_first_batches = observed_skip
        self.pending = None
        self.updated = 2
        self.step_hooks = [self.optimizer.register_step_pre_hook(self.witness.guarded(self.before_update)),
                           self.optimizer.register_step_post_hook(self.witness.guarded(self.after_update))]
        return control

    def before_update(self, optimizer, args, kwargs):
        current = self.trainer.state.global_step
        require(optimizer is self.optimizer and self.updated == current and self.pending is None
                and self.skip_seen and len(self.witness.rng_loads) == 1
                and len(self.witness.inputs) == len(self.witness.outputs) == (current - 1) * 4,
                "Incorrect native AdamW or accumulation boundary")
        self.pending = current + 1
        if current == 2:
            groups = [float(group["lr"]) for group in optimizer.param_groups]
            require(len(groups) == 1 and groups[0] > 0
                    and groups == self.trainer.lr_scheduler.get_last_lr(),
                    "First resumed update must use the restored positive learning rate")
            self.first_before = cpu(self.named)
            self.witness.write("update-3-intent.json", dict(step=3, before=fingerprint(self.first_before), lr=groups))

    def after_update(self, optimizer, args, kwargs):
        next_step = self.trainer.state.global_step + 1
        require(optimizer is self.optimizer and self.pending == next_step,
                "Missing matching AdamW invocation")
        if next_step == 3:
            after = cpu(self.named)
            delta = parameter_delta(self.first_before, after)
            after_pin = fingerprint(after)
            require(after_pin["finite"] and delta["changed_elements"] > 0 and delta["l2"] > 0,
                    "Native update 3 did not change the adapter")
            self.witness.write("update-3-return.json", dict(step=3, after=after_pin, delta=delta))
            del self.first_before
        self.updated = next_step
        self.pending = None

    def on_step_end(self, args, state, control, **kw):
        require(self.pending is None and self.updated == state.global_step
                and self.trainer.lr_scheduler.state_dict()["last_epoch"] == state.global_step
                and not self.trainer.accelerator.optimizer_step_was_skipped,
                "AdamW and scheduler did not both advance to the expected step")
        self.witness.guarded(self.witness.step_end)()
        if state.global_step == 25:
            control.should_save = True
        return control

    def on_save(self, args, state, control, **kw):
        self.witness.guarded(self.witness.checkpoint_saved)()
        return control

    def on_train_end(self, args, state, control, **kw):
        for hook in self.step_hooks:
            hook.remove()
        require(trainer_module.skip_first_batches is self.observed_skip, "Native skip hook changed unexpectedly")
        trainer_module.skip_first_batches = self.original_skip
        self.witness.guarded(self.witness.finish)()
        return control


require(CALLBACK not in callbacks_map, "Duplicate MiniCPM continuation callback")
callbacks_map[CALLBACK] = OffResume
