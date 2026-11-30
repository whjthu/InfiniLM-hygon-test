"""Observe native VizWiz CP3 recovery and save after exactly one actual update."""
import json
import math
import os
from pathlib import Path
import time

from peft import get_peft_model_state_dict
import torch
from swift.callbacks import TrainerCallback, callbacks_map

from vlm.runtime.first_update_audit import fingerprint
from vlm.runtime.first_update_capture import cpu, remaining
from vlm.runtime.gemma_vizwiz_two_updates_inputs import load_index
from vlm.runtime.native_recipe_contract import validate_native_recipe
from vlm.runtime.resume_cursor import plan_epoch_boundary_resume, read_pinned_json
from vlm.runtime.resume_witness import optimizer_fingerprint, pinned_checkpoint, rng_fingerprint, rng_values
from vlm.runtime.vizwiz_cp4_inputs import CORE, LR4, OPEN_SHA, ARROW_SHA, ORIGINAL, need
from vlm.runtime.vizwiz_cp4_observer import Observer, bound_source, TRAINER_PATH, TRAINER_SHA


KEY = "gemma_vizwiz_resume4_witness"
STRUCTURE_SHA = "7bd0b8e46b164ef179ac59a2525322dfb50b6802e3a277c45113a4e9bc6cc8a1"
CP3_ALIAS = Path("/vizwiz-cp3")


class GemmaVizWizResume4(TrainerCallback):
    def check_time(self):
        remaining(self.epoch, self.deadline, time.time(), self.maximum)
        need(time.monotonic() < self.until, "EXACT_RESUME4_MONOTONIC_DEADLINE")

    def write(self, name, result):
        with (self.root / name).open("x", encoding="utf-8") as stream:
            json.dump(result, stream, allow_nan=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())

    def adapter(self):
        return fingerprint(cpu(get_peft_model_state_dict(self.model)))

    def state(self):
        return dict(adapter=self.adapter(), optimizer=optimizer_fingerprint(self.trainer.optimizer.state_dict()),
                    scheduler=fingerprint(cpu(self.trainer.lr_scheduler.state_dict())))

    def on_train_begin(self, args, state, control, **kwargs):
        config = read_pinned_json(Path(os.environ["NATIVE_CONTINUOUS_CONFIG"]),
                                  os.environ["NATIVE_CONTINUOUS_CONFIG_SHA256"], maximum_bytes=65536)
        self.epoch, self.deadline, self.maximum = (float(os.environ[f"NATIVE_CONTINUOUS_{k}"])
                                                   for k in ("EPOCH", "DEADLINE", "MAX_SECONDS"))
        self.until = time.monotonic() + remaining(self.epoch, self.deadline, time.time(), self.maximum)
        self.rank, local = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK"))
        self.request = config["request"]
        need(torch.version.hip == "6.3.26113" and torch.version.cuda is None and torch.cuda.device_count() == 8
             and int(os.environ["WORLD_SIZE"]) == 8 and 0 <= self.rank == local < 8 and torch.cuda.current_device() == local,
             "EXACT_EIGHT_LOCAL_HIP_RANKS")
        binding = read_pinned_json(Path(config["resume4_inputs"]), config["resume4_inputs_SHA256"], maximum_bytes=128 << 10)
        need(binding["schema"] == "vizwiz-native-cp3-resume4-inputs-v1" and binding["request"] == self.request
             and binding["original_request"] == ORIGINAL and binding["original_CP3_reader_stdout_SHA256"] == OPEN_SHA
             and binding["arrow_SHA256"] == ARROW_SHA and config["case"] == "T02.sft"
             and args.resume_only_model is args.ignore_data_skip is args.save_only_model is False
             and Path(args.resume_from_checkpoint) == CP3_ALIAS and CP3_ALIAS.resolve(strict=True) == CP3_ALIAS
             and os.statvfs(CP3_ALIAS).f_flag & os.ST_RDONLY and args.save_steps == 10,
             "EXACT_NATIVE_FULL_CP3_RESUME_INPUT_AND_SCOPE")
        loader = kwargs["train_dataloader"]
        self.expected = pinned_checkpoint(CP3_ALIAS, {name: binding["files"][name] for name in CORE}, 8)
        expected = self.expected
        plan = plan_epoch_boundary_resume(vars(state), expected["args"], checkpoint_step=3, max_steps=25, world_size=8,
                                         per_device_batch=args.per_device_train_batch_size,
                                         gradient_accumulation_steps=args.gradient_accumulation_steps,
                                         dataloader_batches_per_rank=len(loader), allow_mid_epoch=True)
        need(expected["state"]["global_step"] == 3 and args.max_steps == 25
             and (plan["expected_epochs_trained"], plan["expected_batches_to_skip_in_resumed_epoch"]) == (0, 12),
             "EXACT_EPOCH0_THREE_COMPLETED_UPDATES_AND_SKIP12")
        self.model = kwargs.get("model", self.trainer.model)
        structural = read_pinned_json(Path(config["binding"]), STRUCTURE_SHA, maximum_bytes=106000)
        trainables, _ = validate_native_recipe(self.model, args, structural)
        need(len(trainables) == 476 and all(p.device.type == "cuda" and p.device.index == local
             and (p.grad is None or not torch.count_nonzero(p.grad).item()) for _, p in trainables),
             "EXACT_LOCAL_TRAINABLE_SCOPE_AND_EMPTY_ACCUMULATION")
        live = self.state()
        rank_saved = binding["expected_rank_state"][self.rank]
        need(all(live[k] == expected[k] == rank_saved[k] for k in ("adapter", "optimizer", "scheduler"))
             and expected["RNG"][self.rank] == rank_saved["RNG"], "EXACT_RESTORED_CP3_ADAPTER_ADAMW_SCHEDULER_VALUES")
        self.root = Path(args.output_dir) / "resume4-witness" / f"rank-{self.rank:02d}"
        self.root.mkdir(mode=0o700, parents=True)
        self.inputs, self.outputs, self.saved, self.update, self.rng = [], [], [], None, []
        self.source_index = load_index(config)
        self.original_rng = self.trainer._load_rng_state
        bound_source(self.original_rng, TRAINER_PATH, TRAINER_SHA, 512 << 10)
        self.observer = Observer(self, args, loader, dict(config, resume4_binding=binding), torch)
        self.write("restored-cp3.json", dict(rank=self.rank, request=self.request, source_step=3, expected_skip=12,
                   original_state=live, scheduler=self.observer.scheduler_owner.observe(3), current_values_verified=True))

        def observe_rng(checkpoint):
            need(Path(checkpoint) == CP3_ALIAS and not self.rng and not self.inputs and self.trainer.state.global_step == 3,
                 "EXACT_ONCE_NATIVE_PER_RANK_CP3_RNG_LOAD")
            value = self.original_rng(checkpoint)
            actual = rng_fingerprint(rng_values(torch.cuda.get_rng_state_all))
            need(actual == expected["RNG"][self.rank], "EXACT_RESTORED_RANK_PYTHON_NUMPY_CPU_HIP_RNG")
            self.rng.append(actual)
            self.write("restored-rng.json", dict(rank=self.rank, hash=actual, native_call_returned=True))
            return value

        self.rng_hook = observe_rng
        self.trainer._load_rng_state = observe_rng
        self.hooks = [self.model.register_forward_pre_hook(self.before, with_kwargs=True),
                      self.model.register_forward_hook(self.after, with_kwargs=True)]
        return control

    def before(self, model, argv, kwargs):
        self.check_time()
        need(len(self.rng) == 1 and len(self.inputs) == len(self.outputs) < 4 and self.trainer.state.global_step == 3,
             "EXACT_FOUR_FORWARDS_AFTER_NATIVE_RNG_RESTORE")
        witness = self.observer.forward(argv, kwargs)
        rates = [float(group["lr"]) for group in self.trainer.optimizer.param_groups]
        need(rates and all(rate == LR4 for rate in rates), "EXACT_STEP4_NATIVE_RATE_AT_FORWARD")
        self.inputs.append(dict(ordinal=len(self.inputs) + 1, optimizer_learning_rates=rates, **witness))

    def after(self, model, argv, kwargs, output):
        loss = output.get("loss") if isinstance(output, dict) else output.loss
        need(len(self.inputs) == len(self.outputs) + 1 and isinstance(loss, torch.Tensor)
             and loss.numel() == 1 and math.isfinite(float(loss.detach().item())), "EXACT_FINITE_FORWARD_LOSS")
        self.outputs.append(dict(ordinal=len(self.outputs) + 1, loss=fingerprint(cpu(loss))))

    def on_step_end(self, args, state, control, **kwargs):
        self.check_time()
        native, = self.observer.three
        updated = self.state()
        need(state.global_step == 4 and len(self.inputs) == len(self.outputs) == 4 and self.update is None
             and self.trainer.accelerator.optimizer_step_was_skipped is False and native["global_step"] == 4
             and updated["adapter"] != self.expected["adapter"], "EXACT_REAL_POSITIVE_STEP4_RETURN")
        self.update = dict(step=4, native_optimizer=native, native_scheduler=self.observer.scheduler_owner.observe(4),
                           state=updated)
        self.write("update4.json", self.update)
        control.should_save = True
        control.should_training_stop = True
        return control

    def on_save(self, args, state, control, **kwargs):
        self.check_time()
        number = state.global_step
        need(number == 4 and self.update is not None and not self.saved and args.should_save is (self.rank == 0),
             "EXACT_NATIVE_CP4_SAVE_AT_REAL_UPDATE_BOUNDARY")
        folder = Path(args.output_dir) / "checkpoint-4"
        names = {f"rng_state_{self.rank}.pth"}
        if self.rank == 0:
            names |= {name for name in CORE if not name.startswith("rng_state_")}
        need(all((folder / item).is_file() and (folder / item).resolve(strict=True) == folder / item for item in names)
             and self.state() == self.update["state"], "EXACT_CP4_SHARED_AND_LOCAL_RANK_SAVE")
        self.write("checkpoint-4-state.json", dict(request=self.request, rank=self.rank, global_step=4, **self.update["state"],
                   RNG=rng_fingerprint(rng_values(torch.cuda.get_rng_state_all))))
        self.saved.append(4)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        need(state.global_step == 4 and self.saved == [4] and self.update is not None and len(self.rng) == 1
             and len(self.inputs) == len(self.outputs) == 4 and self.trainer._load_rng_state is self.rng_hook,
             "EXACT_ONE_UPDATE_FOUR_FORWARDS_FULL_CP4_AND_NATIVE_STOP")
        self.observer.detach()
        del self.trainer._load_rng_state
        for hook in self.hooks:
            hook.remove()
        self.write("result.json", dict(request=self.request, rank=self.rank, world_size=8, source_step=3, global_step=4,
                   nominal_steps=25, inputs=self.inputs, outputs=self.outputs, optimizer_updates=1,
                   update=self.update, saved_checkpoints=self.saved, RNG_restored=True, skip_batches_observed=12,
                   actual_trainable_scope_passed=True))
        return control


need(KEY not in callbacks_map, "EXCLUSIVE_VIZWIZ_CP4_CALLBACK")
callbacks_map[KEY] = GemmaVizWizResume4
