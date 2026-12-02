"""Swift callback for committed loss rows, safe numeric stop and development plateau."""

from datetime import datetime, timezone
import hashlib
import json
from math import isfinite
import os
from pathlib import Path


def decide(logs, step, eval_history):
    bad = [name for name in ("loss", "eval_loss", "grad_norm")
           if name in logs and not isfinite(float(logs[name]))]
    if bad:
        return "nonfinite_" + bad[0]
    if "eval_loss" in logs and step >= 200 and len(eval_history) >= 3:
        best = min(eval_history[:-2])
        if best > 0 and all(value > best * 1.05 for value in [*eval_history[-2:], logs["eval_loss"]]):
            return "dev_loss_plateau"
    return None


def parameter_hash(model):
    digest = hashlib.sha256()
    count = 0
    for name, parameter in sorted(model.named_parameters()):
        if not parameter.requires_grad:
            continue
        if "lora_" not in name or any(part in name.lower() for part in ("visual.", "vision_tower", "multi_modal_projector")):
            raise ValueError(f"Unexpected trainable tensor {name}")
        values = parameter.detach().float().cpu().contiguous()
        digest.update(name.encode("utf-8") + b"\0" + str(tuple(values.shape)).encode("ascii") + b"\0")
        digest.update(values.numpy().tobytes())
        count += 1
    if count == 0:
        raise ValueError("Model has no unfrozen LoRA tensor")
    return digest.hexdigest(), count


def atomic_json(path, doc):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(doc, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


try:
    from swift.callbacks import TrainerCallback, callbacks_map
except ModuleNotFoundError as exc:
    if exc.name != "swift":
        raise
else:
    class VlmLongProgress(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            expected_size = int(os.environ["VLM_WORLD_SIZE"])
            expected_steps = int(os.environ["VLM_TARGET_STEPS"])
            if args.world_size != expected_size or state.max_steps != expected_steps:
                raise ValueError("Actual Swift world size or step budget differs from the plan")
            if state.is_world_process_zero:
                self.initial, self.count = parameter_hash(kwargs["model"])
                self.started = state.global_step
                if declaration := os.environ.get("VLM_INITIAL_ADAPTER"):
                    from importlib.util import module_from_spec, spec_from_file_location

                    spec = spec_from_file_location("archived_gemma_initializer", Path(__file__).with_name("warm_start.py"))
                    module = module_from_spec(spec)
                    spec.loader.exec_module(module)
                    witness = module.verify_loaded(kwargs["model"], kwargs.get("optimizer"), self.started,
                                                   json.loads(declaration), self.count)
                    path = Path(os.environ["TRAINING_FLOW_DIR"]) / "adapter-initialization.json"
                    if path.is_file() and json.loads(path.read_bytes()) != witness:
                        raise ValueError("An existing initializer witness differs from this attempt")
                    if not path.is_file():
                        atomic_json(path, witness)
            return control

        def on_step_end(self, args, state, control, **kwargs):
            del args, kwargs
            if state.global_step == state.max_steps:
                control.should_evaluate = True
                control.should_save = True
            return control

        def on_train_end(self, args, state, control, **kwargs):
            del args
            if state.is_world_process_zero:
                final, count = parameter_hash(kwargs["model"])
                if count != self.count:
                    raise ValueError("Trainable tensor set changed")
                run = Path(os.environ["TRAINING_FLOW_DIR"])
                atomic_json(run / "parameter-update.json", {"started_global_step": self.started,
                            "global_step": state.global_step, "tensors": count,
                            "initial_sha256": self.initial, "final_sha256": final})
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            import torch.distributed as dist

            del args, kwargs
            if not logs:
                return control
            reason = [None]
            if state.is_world_process_zero:
                history = [entry["eval_loss"] for entry in state.log_history
                           if "eval_loss" in entry and entry.get("step", state.global_step) < state.global_step
                           and isfinite(entry["eval_loss"])]
                reason[0] = decide(logs, state.global_step, history)
                run = Path(os.environ["TRAINING_FLOW_DIR"])
                stamp = datetime.now(timezone.utc).isoformat()
                values = {name: float(logs[name]) for name in ("loss", "eval_loss", "grad_norm", "learning_rate")
                          if name in logs and isfinite(float(logs[name]))}
                if values:
                    with (run / "loss.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({"global_step": state.global_step, "wall_time_utc": stamp, **values},
                                                allow_nan=False) + "\n")
                if reason[0]:
                    atomic_json(run / "stop.json", {"global_step": state.global_step, "reason": reason[0], "utc": stamp})
            if dist.is_initialized():
                dist.broadcast_object_list(reason, src=0)
            if reason[0]:
                control.should_save = reason[0] == "dev_loss_plateau"
                control.should_training_stop = True
            return control

    callbacks_map["vlm_long_progress"] = VlmLongProgress
