"""ms-swift callback that writes job-detail metrics from rank zero."""

import json
import math
import os
from pathlib import Path

from swift.callbacks import TrainerCallback, callbacks_map

from vlm_long_training.progress import atomic_json, parameter_hash


class M01Progress(TrainerCallback):
    def on_init_end(self, args, state, control, **kwargs):
        self.pilot = json.loads(os.environ.get("M01_VALIDATION_SCHEDULE", "null"))
        if not self.pilot:
            return control
        previous = self.trainer.training_step
        self.presentation_count = 0
        self.completed = []
        self.optimizer_updates = []

        def count_presentations(model, inputs, *positional, **options):
            ids, labels = inputs["input_ids"], inputs["labels"]
            if (ids.ndim != 2 or ids.shape[0] != 1 or ids.shape != labels.shape
                    or not 1 <= ids.shape[1] <= 4096 or inputs.get("pixel_values") is None
                    or not bool((labels != -100).any())):
                raise ValueError("Each ART02 microbatch requires one full supervised image row")
            result = previous(model, inputs, *positional, **options)
            self.presentation_count += int(ids.shape[0])
            return result

        self.trainer.training_step = count_presentations
        return control

    def on_optimizer_step(self, args, state, control, optimizer=None, **kwargs):
        if self.pilot:
            if not hasattr(optimizer, "step_was_skipped") or optimizer.step_was_skipped:
                raise ValueError("Cannot confirm a real ART02 optimizer update")
            self.optimizer_updates.append(state.global_step + 1)
        return control

    def on_train_begin(self, args, state, control, **kwargs):
        if args.world_size != int(os.environ["M01_WORLD_SIZE"]):
            raise ValueError("Qwen actual world size differs from the frozen topology")
        self.validation = json.loads(os.environ.get("M01_VALIDATION_SCHEDULE", "null"))
        if self.validation:
            scheduler = getattr(args.lr_scheduler_type, "value", args.lr_scheduler_type)
            if (scheduler != "cosine" or state.global_step != self.validation.get("start", 0)
                    or args.learning_rate != self.validation["learning_rate"]
                    or state.max_steps != self.validation["optimizer_horizon"] or args.gradient_accumulation_steps != 16):
                raise ValueError("Actual scheduler or effective batch differs from the validated Qwen recipe")
            if state.is_world_process_zero:
                atomic_json(Path(os.environ["TRAINING_FLOW_DIR"]) / "scheduler-witness.json",
                            dict(configured_learning_rate=args.learning_rate, scheduler=scheduler,
                                 warmup_steps=args.get_warmup_steps(state.max_steps), horizon=state.max_steps,
                                 gradient_accumulation=args.gradient_accumulation_steps))
        if state.is_world_process_zero:
            self.initial, self.count = parameter_hash(kwargs["model"])
            self.start = state.global_step
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if self.validation:
            expected = list(range(self.validation.get("start", 0) + 1, state.global_step + 1))
            if self.presentation_count != 16 or self.optimizer_updates != expected:
                raise ValueError("Observed ART02 rank accumulation or optimizer-step sequence differs")
            self.completed.append(self.presentation_count)
            self.presentation_count = 0
        if self.validation and state.global_step == self.validation["updates"]:
            control.should_save = True
            control.should_evaluate = "start" in self.validation
            control.should_training_stop = True
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if self.validation:
            if len(self.completed) != self.validation["updates"] - self.validation.get("start", 0) or self.presentation_count:
                raise ValueError("Unfinished ART02 rank coverage")
            rank = args.process_index
            atomic_json(Path(os.environ["TRAINING_FLOW_DIR"]) / f"art02-rank-{rank}-exposure.json",
                        {"rank": rank, "microbatch_rows_per_step": self.completed,
                         "optimizer_updates": self.optimizer_updates})
        if state.is_world_process_zero:
            final, count = parameter_hash(kwargs["model"])
            if count != self.count or self.start >= state.global_step or final == self.initial:
                raise ValueError("Qwen did not demonstrate a real LoRA parameter change")
            atomic_json(Path(os.environ["TRAINING_FLOW_DIR"]) / "parameter-update.json",
                        {"from_step": self.start, "to_step": state.global_step, "tensor_count": count,
                         "before": self.initial, "after": final})
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        del args, kwargs
        if not state.is_world_process_zero or not logs:
            return control
        values = {key: float(logs[key]) for key in ("loss", "eval_loss", "learning_rate", "grad_norm")
                  if key in logs and type(logs[key]) in (int, float) and math.isfinite(logs[key])}
        if values:
            with (Path(os.environ["TRAINING_FLOW_DIR"]) / "loss.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"global_step": state.global_step, **values}, allow_nan=False) + "\n")
        return control


callbacks_map["m01_progress"] = M01Progress
