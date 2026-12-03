"""ms-swift callback that writes job-detail metrics from rank zero."""

import json
import math
import os
from pathlib import Path

from swift.callbacks import TrainerCallback, callbacks_map

from vlm_long_training.progress import atomic_json, parameter_hash


class M01Progress(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        if args.world_size != int(os.environ["M01_WORLD_SIZE"]):
            raise ValueError("Qwen actual world size differs from the frozen topology")
        self.validation = json.loads(os.environ.get("M01_VALIDATION_SCHEDULE", "null"))
        if self.validation:
            scheduler = getattr(args.lr_scheduler_type, "value", args.lr_scheduler_type)
            if (scheduler != "cosine" or args.learning_rate != self.validation["learning_rate"]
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
        if self.validation and state.global_step == self.validation["updates"]:
            control.should_save = True
            control.should_evaluate = False
            control.should_training_stop = True
        return control

    def on_train_end(self, args, state, control, **kwargs):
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
