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


def check_adapter_initialization(model, optimizer, start, source):
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    if start != 0 or optimizer is None or len(optimizer.state) != 0:
        raise ValueError("An initialized run must start at step zero with a fresh optimizer")
    path = Path(source["path"]) / "adapter_model.safetensors"
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != source["adapter_files_sha256"][path.name]:
        raise ValueError("Archived adapter weights changed before training")
    saved = load_file(path)
    active = get_peft_model_state_dict(model)
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not saved or saved.keys() != active.keys() or len(trainable) != len(saved):
        raise ValueError("Loaded trainable adapter differs from the archived tensor inventory")
    if any(not torch.equal(tensor.detach().cpu(), saved[name].to(dtype=tensor.dtype))
           for name, tensor in active.items()):
        raise ValueError("Loaded LoRA tensor contents do not match the archived adapter")
    return dict(source, matched_tensors=len(saved), optimizer_initial_entries=0)


class MiniCPMProgress(TrainerCallback):
    def on_init_end(self, args, state, control, **kwargs):
        self.pilot = json.loads(os.environ.get("MINICPM_QUALIFICATION", "null"))
        if self.pilot is None:
            return control
        trainer = self.trainer
        encode = trainer.train_dataset.encode_func
        collate = trainer.data_collator
        train_step = trainer.training_step
        self.inputs_by_step = []
        self.current_inputs = []
        key = "_minicpm_pilot_image_key"

        def encode_with_identity(row, **options):
            [image] = row["images"]
            path = image["path"] if isinstance(image, dict) else image
            if not isinstance(path, str) or not Path(path).is_absolute():
                raise ValueError("Pilot needs the actual absolute source image path")
            return dict(encode(row, **options), **{key: sha256(path.encode("utf-8")).digest()})

        def collate_with_identity(rows, *positional, **options):
            import torch

            images = [row.pop(key, None) for row in rows]
            batch = collate(rows, *positional, **options)
            if any(image is not None for image in images):
                if any(image is None for image in images):
                    raise ValueError("Mixed traced/untraced MiniCPM inputs")
                batch[key] = torch.tensor([list(image) for image in images], dtype=torch.uint8)
            return batch

        def trace_training_step(model, inputs, *positional, **options):
            ids = inputs.pop(key)
            loss = train_step(model, inputs, *positional, **options)
            self.current_inputs.extend(bytes(row).hex() for row in ids.tolist())
            return loss

        trainer.train_dataset.encode_func = encode_with_identity
        trainer.data_collator = collate_with_identity
        trainer.training_step = trace_training_step
        return control

    def on_train_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
        if self.pilot is not None and (state.global_step != 0 or state.max_steps != self.pilot["horizon"]
                or args.world_size != self.pilot["ranks"]
                or args.gradient_accumulation_steps * args.world_size != self.pilot["batch"]):
            raise ValueError("Actual MiniCPM pilot horizon, world size or batch differs")
        if state.is_world_process_zero:
            self.root = Path(os.environ["TRAINING_FLOW_DIR"])
            self.original = parameters(model)
            self.start = state.global_step
            self.updates = []
            self.init_adapter = None
            if spec := os.environ.get("TRAINING_INIT_ADAPTER"):
                self.init_adapter = check_adapter_initialization(model, optimizer, self.start, json.loads(spec))
                path = self.root / "adapter-initialization.json"
                with path.open("x", encoding="utf-8") as stream:
                    json.dump(self.init_adapter, stream, allow_nan=False)
                    stream.write("\n")
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if self.pilot is None:
            return control
        if len(self.current_inputs) != self.pilot["batch"] // self.pilot["ranks"]:
            raise ValueError("Actual per-rank microbatch coverage differs")
        self.inputs_by_step.append(self.current_inputs)
        self.current_inputs = []
        if state.global_step == self.pilot["updates"]:
            control.should_evaluate = False
            control.should_save = True
            control.should_training_stop = True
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
        if self.pilot is not None:
            rank = args.process_index
            path = Path(os.environ["TRAINING_FLOW_DIR"]) / f"pilot-inputs-rank{rank}.json"
            with path.open("x", encoding="utf-8") as stream:
                json.dump(dict(rank=rank, steps=self.inputs_by_step), stream, allow_nan=False)
        if state.is_world_process_zero:
            result = dict(first_step=self.start, final_step=state.global_step, actual_updates=self.updates,
                          initial_adapter_sha256=self.original, final_adapter_sha256=parameters(model))
            if self.init_adapter:
                result["init_adapter"] = self.init_adapter
            path = self.root / "optimizer-witness.json"
            temp = path.with_name(".optimizer-witness.new")
            temp.write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(path)
        return control


callbacks_map["minicpm_long_progress"] = MiniCPMProgress
