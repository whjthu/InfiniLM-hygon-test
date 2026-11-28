"""Observe one real native MiniCPM update after CP2 without changing skip or recipe."""
from hashlib import sha256
import inspect
from itertools import islice
import json
import math
import os
from pathlib import Path

from accelerate.data_loader import SkipBatchSampler, skip_first_batches
from swift.dataloader.shard import BatchSamplerShard, DataLoaderShard
from minicpm_usgs_witness import (TreasuryBase, TreasuryResumeWitness, callbacks_map, cpu,
                                 fingerprint, require, torch, trainer_module, TRAINER_SHA256)
from vlm.runtime.first_update_audit import parameter_delta
from contract import positive_rates, source_mask
import order


def counters(opt):
    values = []
    for slot in opt.state.values():
        value = slot["step"]
        values.append(float(value.item()) if isinstance(value, torch.Tensor) else float(value))
        require("exp_avg" in slot and "exp_avg_sq" in slot, "CP3_NATIVE_ADAMW_MOMENTS")
    return values


class CP3Witness(TreasuryResumeWitness):
    def __init__(self, owner, slots, *args, **kwargs):
        self.owner = owner
        self.slots = slots
        super().__init__(*args, **kwargs)

    def before(self, module, argv, kwargs):
        self.owner.verify_live_sampler()
        ordinal = len(self.inputs)
        require(ordinal < 4 and self.trainer.state.global_step == 2 and len(self.rng_loads) == 1,
                "CP3_ACTUAL_INPUT_BEFORE_MODEL_AND_AFTER_DEVICE_RNG")
        slot = self.slots[ordinal]
        ids, labels = kwargs["input_ids"], kwargs["labels"]
        require(isinstance(ids, torch.Tensor) and isinstance(labels, torch.Tensor)
                and ids.ndim == labels.ndim == 2 and tuple(ids.shape) == tuple(labels.shape) == (1, slot["width"])
                and ids.device == labels.device == torch.device("cuda", self.rank),
                "CP3_EXPECTED_ACTUAL_MODEL_ENTRY_WIDTH_AND_OWNER")
        count, pin = source_mask(labels)
        require(count == slot["supervised"], "CP3_EXPECTED_ACTUAL_SHIFTED_SUPERVISION")
        self.write(f"actual-input-{ordinal+1}.json",
                   dict(slot=ordinal+1, logical=slot["logical"], physical=slot["physical"], source=slot["source"],
                        width=slot["width"], shifted_supervised=count, actual_positions_SHA256=pin,
                        CPU_5471_positions_equal=pin == slot["CPU_positions_SHA256"], historical_GPU_positions_verified=False))
        super().before(module, argv, kwargs)

    def complete(self, optimizer_record):
        require(len(self.inputs) == len(self.outputs) == 4 and len(self.steps) == len(self.saved) == len(self.rng_loads) == 1
                and self.trainer.state.global_step == self.saved[0] == 3 and self.rng_loads[0]["saved_equal"] is True,
                "CP3_EXACT_COMPLETE_NATIVE_RESUME")
        self.detach()
        self.write("result.json", dict(request=self.owner.config["request"], rank=self.rank, world_size=8,
            plan=self.plan, RNG_loads=self.rng_loads, inputs=self.inputs, outputs=self.outputs,
            steps=self.steps, saved_checkpoints=self.saved, completed_global_step=3,
            native_resume_window_complete=True, historical_GPU_positions_verified=False, optimizer=optimizer_record))


class CP3(TreasuryBase):
    def on_train_begin(self, args, state, control, **kw):
        _, named = self.setup(args, state, kw, 2)
        require(sha256(Path(trainer_module.__file__).read_bytes()).hexdigest() == TRAINER_SHA256
                and args.max_steps == 25 and args.resume_only_model is args.ignore_data_skip is False
                and args.gradient_accumulation_steps == 4 and args.dataloader_num_workers == 4,
                "CP3_ORIGINAL_TRAINER_AND_UNCHANGED_NATIVE_ARGS")
        require(Path(self.config["checkpoint"]) == order.CP2 and Path(args.resume_from_checkpoint) == order.CP2,
                "CP3_ORIGINAL_READONLY_CHECKPOINT_PATH")
        path = Path(self.config["slots"])
        plan = json.loads(order.read(path, self.config["slots_SHA256"], 65536))
        require(plan["request"] == self.config["request"] and len(plan["ranks"]) == 8
                and len(plan["ranks"][self.rank]) == 4, "CP3_PRIVATE_EXPECTED_FOUR_SLOTS")
        self.slots = plan["ranks"][self.rank]
        self.named = dict(named)
        self.witness = CP3Witness(self, self.slots, self.trainer, self.model, kw["train_dataloader"], self.root,
            self.config["checkpoint"], self.config["checkpoint_files"], rank=self.rank, world_size=8,
            checkpoint_step=2, max_steps=25, epoch=self.epoch, deadline=self.deadline, max_seconds=self.maximum,
            device_rng=torch.cuda.get_rng_state_all, allow_mid_epoch=True)
        require(self.witness.plan["expected_epochs_trained"] == 0
                and self.witness.plan["expected_batches_to_skip_in_resumed_epoch"] == 8,
                "CP3_ORIGINAL_NATIVE_MID_EPOCH_SKIP")
        self.active_skip = trainer_module.skip_first_batches
        require(inspect.getsourcefile(self.active_skip) == str(order.PROVIDERS["mixin"][0]),
                "CP3_ACTIVE_SWIFT_SKIP_SOURCE")
        order.read(order.PROVIDERS["mixin"][0], order.PROVIDERS["mixin"][1], 512 << 10)
        order.read(order.PROVIDERS["shard"][0], order.PROVIDERS["shard"][1], 512 << 10)
        order.read(order.ACCELERATE, order.CANDIDATE_ACCELERATE, 512 << 10, exact=66830)
        info = inspect.getclosurevars(self.active_skip).nonlocals
        require(info.get("self") is self.trainer and info.get("origin_skip_first_batches") is skip_first_batches
                and type(kw["train_dataloader"]) is DataLoaderShard, "CP3_ACTUAL_TRAINER_SWIFT_PATCH")
        self.resumed = None
        self.verified_sampler = False

        def observed(loader, skipped):
            self.check_time()
            require(self.resumed is None and loader is kw["train_dataloader"] and len(loader) == 100 and skipped == 8,
                    "CP3_UNCHANGED_SWIFT_SKIP_EIGHT")
            out = self.active_skip(loader, skipped)
            require(type(out) is DataLoaderShard and out is not loader and len(out) == 92
                    and type(out.batch_sampler) is SkipBatchSampler and out.batch_sampler.skip_batches == 8
                    and type(out.batch_sampler.batch_sampler) is BatchSamplerShard
                    and out.batch_sampler.batch_sampler is not loader.batch_sampler, "CP3_FRESH_NATIVE_NESTED_SAMPLER")
            self.resumed = out
            return out

        self.observed_skip = observed
        trainer_module.skip_first_batches = observed
        opt = self.trainer.optimizer
        from accelerate.optimizer import AcceleratedOptimizer
        if type(opt) is AcceleratedOptimizer:
            opt = opt.optimizer
        require(type(opt) is torch.optim.AdamW and len(opt.param_groups) == 1
                and [id(p) for p in opt.param_groups[0]["params"]] == [id(p) for p in self.named.values()],
                "CP3_ADAMW_ORDERED_NAMED_TRAINABLES")
        require(counters(opt) == [2.0] * len(self.named), "CP3_ALL_ACTUAL_ADAMW_STEP_TWO")
        for p in self.named.values():
            values = opt.state[p]
            require(all(values[name].shape == p.shape and values[name].device == p.device
                        for name in ("exp_avg","exp_avg_sq")), "CP3_NAMED_RESTORED_ADAM_MOMENT_SHAPES")
        self.opt = opt
        self.saved_rates = [float(x) for x in self.trainer.lr_scheduler.get_last_lr()]
        require(self.trainer.lr_scheduler.state_dict()["last_epoch"] == 2, "CP3_RESTORED_NATIVE_SCHEDULER_TWO")
        positive_rates(self.saved_rates, [float(group["lr"]) for group in self.opt.param_groups])
        self.pending = self.optimizer = None
        self.step_hooks = [opt.register_step_pre_hook(self.before_update), opt.register_step_post_hook(self.after_update)]
        self.saved_rng = False
        return control

    def verify_live_sampler(self):
        if self.verified_sampler:
            return
        require(self.resumed is not None and trainer_module.skip_first_batches is self.observed_skip,
                "CP3_REAL_SWIFT_SKIP_OCCURRED")
        wrapper = self.resumed.batch_sampler
        sampler = wrapper.batch_sampler
        exact = {"rank": self.rank, "world_size": 8, "tp_size": 1, "total_samples": 100, "batch_size": 1,
                 "base_seed": 42, "curr_seed": 42, "group_by_length": False, "shuffle": True, "drop_last": False}
        require(all(getattr(sampler, k) == v for k, v in exact.items()), "CP3_EXACT_LIVE_RANK_SAMPLER")
        state = torch.get_rng_state()
        iterator = iter(wrapper)
        wanted = [[x["logical"]] for x in self.slots]
        observed = list(islice(iterator, 4))
        require(observed == wanted and torch.equal(torch.get_rng_state(), state), "CP3_EXACT_REAL_NATIVE_NEXT_FOUR_INDICES")
        self.witness.write("native-data-skip.json", dict(rank=self.rank, skipped=8, retained=92,
                           sampler_seeds=[42, 42], actual_next_four_LOGICAL_SHA256=sha256(order.wire(observed)).hexdigest(),
                           production_loader_iterator_reused=False))
        self.verified_sampler = True

    def before_update(self, optimizer, args, kwargs):
        self.check_time()
        require(optimizer is self.opt and self.trainer.state.global_step == 2 and self.pending is self.optimizer is None
                and len(self.witness.inputs) == len(self.witness.outputs) == 4
                and counters(optimizer) == [2.0] * len(self.named), "CP3_ONE_ACTUAL_ADAMW_CALL")
        lr = [float(g["lr"]) for g in optimizer.param_groups]
        positive_rates(self.saved_rates, lr)
        grad = [p.grad.detach().float() for p in self.named.values() if p.grad is not None]
        require(len(grad) == len(self.named) and all(bool(torch.isfinite(g).all()) for g in grad), "CP3_FINITE_ALL_NAMED_GRADIENTS")
        grad_norm = math.sqrt(sum(float(g.square().sum().item()) for g in grad))
        require(math.isfinite(grad_norm) and grad_norm > 0, "CP3_NONZERO_NATIVE_GRADIENT")
        before = cpu(self.named)
        self.pending = before, lr, grad_norm
        self.witness.write("adamw-3-intent.json", dict(global_step=2, lr=lr, gradient_l2=grad_norm, before=fingerprint(before)))

    def after_update(self, optimizer, args, kwargs):
        require(optimizer is self.opt and self.pending is not None and self.optimizer is None
                and counters(optimizer) == [3.0] * len(self.named), "CP3_ALL_ACTUAL_ADAMW_STEP_THREE")
        before, lr, gradient = self.pending
        after = cpu(self.named)
        delta = parameter_delta(before, after)
        before_pin, after_pin = fingerprint(before), fingerprint(after)
        require(before_pin["finite"] and after_pin["finite"] and before_pin["SHA256"] != after_pin["SHA256"]
                and delta["changed_elements"] > 0 and delta["l2"] > 0, "CP3_REAL_POSITIVE_PARAMETER_CHANGE")
        self.optimizer = dict(lr=lr, gradient_l2=gradient, before=before_pin, after=after_pin,
                              parameter_delta=delta, slots=len(self.named), steps=[2, 3])
        self.pending = None
        self.witness.write("adamw-3-return.json", self.optimizer)

    def on_step_end(self, args, state, control, **kw):
        require(state.global_step == 3 and self.optimizer is not None and self.pending is None
                and self.trainer.lr_scheduler.state_dict()["last_epoch"] == 3
                and not self.trainer.accelerator.optimizer_step_was_skipped, "CP3_EXACT_UNSKIPPED_UPDATE_AND_SCHEDULER")
        self.witness.guarded(self.witness.step_end)()
        control.should_save = True
        control.should_training_stop = True
        return control

    def on_save(self, args, state, control, **kw):
        require(state.global_step == 3 and self.witness.saved == [], "CP3_ONE_NATIVE_SAVE")
        self.witness.saved.append(3)
        self.witness.progress()
        return control

    def on_train_end(self, args, state, control, **kw):
        require(trainer_module.skip_first_batches is self.observed_skip, "CP3_SKIP_PATCH_RESTORE_IDENTITY")
        trainer_module.skip_first_batches = self.active_skip
        for hook in self.step_hooks:
            hook.remove()
        self.witness.complete(self.optimizer)
        return control


require("minicpm_off_native_cp3" not in callbacks_map, "CP3_NEW_SWIFT_CALLBACK")
callbacks_map["minicpm_off_native_cp3"] = CP3
