"""Preserve the native MiniCPM resume and observe one scheduled update."""
from hashlib import sha256
import math
from pathlib import Path

from accelerate.optimizer import AcceleratedOptimizer
from minicpm_usgs_witness import (TRAINER_SHA256, TreasuryBase, TreasuryResumeWitness, callbacks_map,
                                  cpu, fingerprint, require, torch, trainer_module)
import ordered_optimizer as order
import step4_binding as step4
from resume_binding import CALLBACK, load_source_checkpoint as load_original_cp2_order
from vlm.runtime.first_update_audit import parameter_delta
from vlm.runtime.resume_witness import rng_fingerprint, rng_values


class Step4Witness(TreasuryResumeWitness):
    def __init__(self, owner, *args, **kwargs):
        self.owner = owner
        super().__init__(*args, **kwargs)

    def before(self, module, args, kwargs):
        require(self.owner.skip_seen, "EXACT_STEP4_FORWARD_AFTER_NATIVE_DATA_SKIP")
        super().before(module, args, kwargs)
        index = len(self.inputs)
        step4.check_input(self.inputs[-1], self.owner.original_inputs[index - 1], index)


class Step4Resume(TreasuryBase):
    def on_train_begin(self, args, state, control, **kw):
        _, named = self.setup(args, state, kw, 3)
        require(sha256(Path(trainer_module.__file__).read_bytes()).hexdigest() == TRAINER_SHA256,
                "EXACT_ORIGINAL_NATIVE_TRAINER_PROVIDER")
        require(Path(args.resume_from_checkpoint) == step4.CHECKPOINT
                and args.resume_only_model is False and args.ignore_data_skip is False
                and args.gradient_accumulation_steps == args.dataloader_num_workers == 4,
                "EXACT_CP3_NATIVE_RESUME_ENGINE_AND_RECIPE")
        self.original_inputs = step4.original_rank(self.rank)
        opt = self.trainer.optimizer
        self.optimizer = opt.optimizer if type(opt) is AcceleratedOptimizer else opt
        require(type(self.optimizer) is torch.optim.AdamW, "EXACT_NATIVE_RAW_ADAMW")
        self.named = dict(named)
        pins, self.groups, parent_state, proof = step4.load_cp3_order(order, load_original_cp2_order)
        require(self.config["checkpoint"] == str(step4.CHECKPOINT) and self.config["checkpoint_files"] == pins,
                "EXACT_FULL_CP3_PRODUCTION_BINDING")
        self.lr = self.trainer.lr_scheduler
        step4.verify_slots(order, self.optimizer, self.model, self.groups, torch, 3)
        step4.schedule(self.lr.state_dict(), self.optimizer.param_groups[0], 3)
        loader = kw["train_dataloader"]
        self.skip_seen = False
        self.witness = Step4Witness(self, self.trainer, self.model, loader, self.root, str(step4.CHECKPOINT), pins,
            rank=self.rank, world_size=8, checkpoint_step=3, max_steps=25, epoch=self.epoch,
            deadline=self.deadline, max_seconds=self.maximum, device_rng=torch.cuda.get_rng_state_all,
            allow_mid_epoch=True)
        require(self.witness.plan["expected_batches_to_skip_in_resumed_epoch"] == 12
                and self.witness.planned_inputs == 88 and self.witness.expected_saved == [10, 20, 25]
                and all(self.witness.expected[key] == value for key, value in parent_state.items()),
                "EXACT_6355_LIVE_NATIVE_RESTORE_AND_EPOCH0_CURSOR")
        self.witness.stop_step = self.witness.diagnostic_stop_step = 4
        self.witness.planned_inputs = 4
        self.witness.expected_saved = [4]
        self.witness.plan.update(diagnostic_stop_global_step=4, declared_observation_updates=1,
                                 declared_observation_micro_forwards=4, expected_saved_checkpoints=[4])
        self.witness.progress()
        self.witness.write("restored-ordered-adamw.json", dict(
            source_request=step4.CP3_SCOPE, producer_order_request=proof["request"], rank=self.rank, step=3,
            ordered_groups_SHA256=proof["ordered_groups_SHA256"], live_named_slots=len(self.named),
            inventory_SHA256=step4.INVENTORY_SHA))
        self.original_skip = trainer_module.skip_first_batches

        def observed(original, count):
            self.check_time()
            require(not self.skip_seen and original is loader and count == 12, "EXACT_NATIVE_SKIP12")
            remaining = self.original_skip(original, count)
            require(len(remaining) == 88, "EXACT_NATIVE_SKIP12_RETAINS88")
            self.witness.write("native-data-skip.json", dict(rank=self.rank, skipped=count, retained=len(remaining)))
            self.skip_seen = True
            return remaining

        self.observed = observed
        trainer_module.skip_first_batches = observed
        self.pending = self.updated = False
        self.hooks = [self.optimizer.register_step_pre_hook(self.witness.guarded(self.before_adamw)),
                      self.optimizer.register_step_post_hook(self.witness.guarded(self.after_adamw))]
        return control

    def before_adamw(self, opt, args, kwargs):
        require(opt is self.optimizer and self.trainer.state.global_step == 3 and not self.pending and not self.updated
                and self.skip_seen and len(self.witness.rng_loads) == 1
                and len(self.witness.inputs) == len(self.witness.outputs) == 4,
                "EXACT_ONE_STEP4_RAW_ADAMW_AFTER_FOUR_VERIFIED_FORWARDS")
        step4.verify_slots(order, opt, self.model, self.groups, torch, 3)
        step4.schedule(self.lr.state_dict(), opt.param_groups[0], 3)
        self.before = cpu(self.named)
        before = fingerprint(self.before)
        require(before["finite"], "FINITE_CP3_BEFORE_RAW_STEP4")
        self.pending = True
        order.durable(self.root / "update-4-intent.json", dict(step=4, before=before, lr=[step4.NATIVE_LR]))

    def after_adamw(self, opt, args, kwargs):
        require(opt is self.optimizer and self.pending and not self.updated
                and self.trainer.state.global_step == 3, "EXACT_RAW_STEP4_RETURN_BEFORE_SCHEDULER")
        step4.verify_slots(order, opt, self.model, self.groups, torch, 4)
        step4.schedule(self.lr.state_dict(), opt.param_groups[0], 3)
        after = cpu(self.named)
        change = parameter_delta(self.before, after)
        signed = fingerprint(after)
        require(signed["finite"] and change["changed_elements"] > 0
                and math.isfinite(change["l2"]) and change["l2"] > 0, "EXACT_POSITIVE_FINITE_NATIVE_STEP4_CHANGE")
        order.durable(self.root / "update-4-return.json",
                      dict(step=4, after=signed, delta=change, applied_lr=step4.NATIVE_LR, slots_advanced=372))
        del self.before
        self.pending, self.updated = False, True

    def on_step_end(self, args, state, control, **kw):
        require(self.updated and not self.pending and state.global_step == 4
                and not self.trainer.accelerator.optimizer_step_was_skipped,
                "EXACT_REAL_UNSKIPPED_UPDATE4")
        step4.schedule(self.lr.state_dict(), self.optimizer.param_groups[0], 4)
        self.witness.guarded(self.witness.step_end)()
        order.durable(self.root / "update-4-scheduler.json",
                      dict(step=4, last_epoch=4, next_lr=step4.NEXT_LR, nominal_max_steps=25))
        self.witness.diagnostic_stop_requested = True
        control.should_save = control.should_training_stop = True
        self.witness.progress()
        return control

    def on_save(self, args, state, control, **kw):
        self.witness.guarded(self.witness.checkpoint_saved)()
        order.durable(self.root / "checkpoint-4-rng.json",
                      dict(rank=self.rank, step=4, fingerprint=rng_fingerprint(rng_values(torch.cuda.get_rng_state_all))))
        return control

    def on_train_end(self, args, state, control, **kw):
        for hook in self.hooks:
            hook.remove()
        require(trainer_module.skip_first_batches is self.observed, "EXACT_RESTORE_OWNED_NATIVE_SKIP_HOOK")
        trainer_module.skip_first_batches = self.original_skip
        self.witness.guarded(self.witness.finish)()
        return control


require(CALLBACK not in callbacks_map, "DUPLICATE_NATIVE_MINICPM_STEP4_CALLBACK")
callbacks_map[CALLBACK] = Step4Resume
