"""Write MiniCPM loss and optimizer evidence from the real Swift callback."""

from hashlib import sha256
import json
import math
import os
from pathlib import Path

from swift.callbacks import TrainerCallback, callbacks_map


def parameters(model):
    import torch

    active = [(name, tensor) for name, tensor in model.named_parameters() if tensor.requires_grad]
    if not active or any("lora_" not in name for name, _ in active):
        raise ValueError("Actual MiniCPM trainable parameters are not limited to LoRA")
    digest = sha256()
    for name, tensor in sorted(active):
        raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(raw)
    return digest.hexdigest()


class MiniCPMProgress(TrainerCallback):
    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if state.is_world_process_zero:
            self.root = Path(os.environ["TRAINING_FLOW_DIR"])
            self.original = parameters(model)
            self.start = state.global_step
            self.updates = []
        return control

    def on_optimizer_step(self, args, state, control, optimizer=None, **kwargs):
        if state.is_world_process_zero:
            if not hasattr(optimizer, "step_was_skipped"):
                raise ValueError("Cannot prove whether the accelerator optimizer step ran")
            if not optimizer.step_was_skipped:
                self.updates.append(state.global_step + 1)
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs:
            return control
        values = {}
        for key in ("loss", "eval_loss", "learning_rate", "grad_norm"):
            if key not in logs:
                continue
            val = float(logs[key])
            if not math.isfinite(val):
                raise ValueError(f"Nonfinite trainer metric: {key}")
            values[key] = val
        if values:
            with (self.root / "loss.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(global_step=state.global_step, **values), allow_nan=False) + "\n")
        return control

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if state.is_world_process_zero:
            result = dict(first_step=self.start, final_step=state.global_step, actual_updates=self.updates,
                          initial_adapter_sha256=self.original, final_adapter_sha256=parameters(model))
            path = self.root / "optimizer-witness.json"
            temp = path.with_name(".optimizer-witness.new")
            temp.write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(path)
        return control


callbacks_map["minicpm_long_progress"] = MiniCPMProgress
