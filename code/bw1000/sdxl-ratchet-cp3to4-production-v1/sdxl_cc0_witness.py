"""Observe the exact native operands and the actual AdamW update in-process."""

from hashlib import sha256
import json
import math
import os
from pathlib import Path


from ratchet_input import CAPTION, match_native_view
import cp4_contract as cp4


def require(condition, code):
    if not condition:
        raise ValueError(code)


def exclusive(path, record):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def tensor_bytes(tensor):
    import torch

    return tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()


def tensor_record(tensor, shape, device, dtype=None):
    require(tuple(tensor.shape) == shape and str(tensor.device) == device
            and (dtype is None or str(tensor.dtype) == dtype), "LIVE_OPERAND_SHAPE_DTYPE_DEVICE")
    require(bool(tensor.detach().isfinite().all()), "NONFINITE_LIVE_OPERAND")
    return dict(shape=list(tensor.shape), dtype=str(tensor.dtype), device=device,
                SHA256=sha256(tensor_bytes(tensor)).hexdigest())


class Witness:
    def __init__(self, args, accelerator):
        import torch

        require((args.max_train_steps, args.resolution, args.rank, args.train_batch_size,
                 args.gradient_accumulation_steps, args.mixed_precision, args.lr_scheduler,
                 args.lr_warmup_steps, args.learning_rate, args.checkpointing_steps,
                 args.noise_offset) == (25, 256, 4, 1, 1, "bf16", "constant", 0, 1e-4, 1, 0)
                and not any((args.train_text_encoder, args.gradient_checkpointing,
                             args.random_flip, args.validation_prompt, args.push_to_hub, args.dataset_name,
                             args.pretrained_vae_model_name_or_path, args.genmlu_full_checkpoint))
                and args.center_crop and args.prediction_type is None
                and args.resume_from_checkpoint == "/original-state/checkpoint-3", "EXACT_CONTINUATION_RECIPE")
        require(accelerator.num_processes == 1 and accelerator.is_main_process
                and accelerator.device.type == "cuda" and accelerator.device.index in (0, None)
                and torch.cuda.device_count() == 1 and torch.cuda.current_device() == 0 and torch.version.hip,
                "EXACT_SINGLE_HIP_DEVICE")
        self.device = "cuda:0"
        self.out = Path(args.output_dir)
        self.data = Path(args.train_data_dir)
        self.step = 3
        self.views = set()

    def before_forward(self, batch, transform, **operands):
        import torch

        keys = (batch["input_ids_one"], batch["input_ids_two"])
        require(all(tuple(value.shape) == (1, 77) and value.dtype == torch.int64
                    and str(value.device) == self.device for value in keys), "NATIVE_TOKEN_SHAPE")
        hashes = tuple(sha256(tensor_bytes(value)).hexdigest() for value in keys)
        require(batch["original_sizes"] == [(256, 256)] and batch["crop_top_lefts"] == [(0, 0)],
                "Unexpected native crop or source dimensions")
        role = match_native_view(self.data, batch["pixel_values"].detach().cpu(), transform, torch.equal)
        require(self.step == 3 and role == cp4.ROLE and not self.views
                and self.first_projection["role"] == role, "EXACT_ALREADY_VERIFIED_VIEW00")
        self.views.add(role)
        shapes = {"pixels": (1, 3, 256, 256), "clean_latent": (1, 4, 32, 32),
                  "noise": (1, 4, 32, 32), "noisy_latent": (1, 4, 32, 32), "timestep": (1,),
                  "sequence": (1, 77, 2048), "pooled": (1, 1280), "time_ids": (1, 6)}
        require(set(operands) == set(shapes), "MISSING_NATIVE_OPERAND")
        devices = {"pixels": "torch.float32", "timestep": "torch.int64", **{
            key: "torch.bfloat16" for key in shapes if key not in ("pixels", "timestep")}}
        records = {name: tensor_record(operands[name], shape, self.device, devices[name])
                   for name, shape in shapes.items()}
        self.forward = dict(role=role, caption_SHA256=CAPTION, tokens_SHA256=list(hashes), operands=records,
                            timestep=int(operands["timestep"].item()))
        exclusive(self.out / f"before-forward-{self.step + 1}.json", self.forward)

    def before_step(self, unet, optimizer, accelerator, loss, grad_norm, prediction, target, prediction_type):
        import torch

        require(accelerator.sync_gradients and prediction_type == "epsilon", "NATIVE_UPDATE_NOT_SYNCHRONIZED")
        peft = accelerator.unwrap_model(unet).peft_config
        require(set(peft) == {"default"} and (peft["default"].r, peft["default"].lora_alpha) == (4, 4)
                and set(peft["default"].target_modules) == {"to_k", "to_q", "to_v", "to_out.0"},
                "NATIVE_LORA_CONFIGURATION_CHANGED")
        native = optimizer.optimizer
        self.named = sorted((name, value) for name, value in unet.named_parameters() if value.requires_grad)
        group_values = [value for group in native.param_groups for value in group["params"]]
        require(type(native) is torch.optim.AdamW and native.state and len(native.param_groups) == 1
                and bool(self.named) and all("lora_" in name for name, _ in self.named)
                and {id(value) for _, value in self.named} == {id(value) for value in group_values}
                and len(self.named) == len(group_values), "EXACT_RESUMED_LORA_ADAMW_OWNERSHIP")
        self.lr = float(native.param_groups[0]["lr"])
        self.loss, self.grad_norm = float(loss.detach().item()), float(grad_norm.detach().item())
        require(self.lr == 1e-4 and math.isfinite(self.loss) and self.loss >= 0
                and math.isfinite(self.grad_norm) and self.grad_norm > 0, "NATIVE_LOSS_GRAD_OR_LR")
        require(all(str(value.device) == self.device and bool(value.detach().isfinite().all())
                    for _, value in self.named), "NONFINITE_OR_WRONG_DEVICE_LORA")
        self.grad_names = {name for name, value in self.named if value.grad is not None}
        require(self.grad_names and all(bool(value.grad.detach().isfinite().all())
                                        for _, value in self.named if value.grad is not None), "NONFINITE_LORA_GRAD")
        self.before = {name: sha256(tensor_bytes(value)).hexdigest() for name, value in self.named}
        require({id(value) for name, value in self.named if name in self.grad_names}
                == {id(value) for value in native.state}
                and all(int(slot["step"].item()) == self.step for slot in native.state.values()),
                "EXACT_CURRENT_ADAMW_SLOTS")
        self.loss_operands = {name: tensor_record(value, (1, 4, 32, 32), self.device)
                              for name, value in (("prediction", prediction), ("target", target))}
        exclusive(self.out / f"before-adamw-{self.step + 1}.json", dict(applied_lr=self.lr, loss=self.loss,
                  grad_norm_preclip=self.grad_norm, gradient_tensor_count=len(self.grad_names),
                  loss_operands=self.loss_operands, parameters_before_SHA256=digest(self.before)))

    def after_step(self, optimizer, accelerator):
        native = optimizer.optimizer
        require(not optimizer.step_was_skipped and not accelerator.optimizer_step_was_skipped
                and all(int(native.state[value]["step"].item()) == self.step + 1
                        for name, value in self.named if name in self.grad_names)
                and len(native.state) == len(self.grad_names), "ADAMW_SKIPPED_OR_WRONG_COUNTER")
        require(all(bool(value.detach().isfinite().all()) for _, value in self.named), "NONFINITE_UPDATED_LORA")
        after = {name: sha256(tensor_bytes(value)).hexdigest() for name, value in self.named}
        changed = sum(self.before[name] != value for name, value in after.items())
        require(changed > 0, "NO_ACTUAL_LORA_PARAMETER_CHANGE")
        self.step += 1
        exclusive(self.out / f"adamw-{self.step}.json", dict(global_step=self.step, skipped=False,
                  applied_lr=self.lr, loss=self.loss, grad_norm_preclip=self.grad_norm, changed_tensors=changed,
                  trainable_tensors=len(after), before_SHA256=digest(self.before), after_SHA256=digest(after),
                  planned_scheduler_steps=25, consumed_role=self.forward["role"]))

    def after_resume(self, model, optimizer, scheduler, step, accelerator, raw_loader, loader, generator):
        import numpy as np
        import torch

        bundle = cp4.binding()
        native = optimizer.optimizer
        named = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
        ids = {id(value) for _, value in named}
        groups = native.param_groups
        state_ids = {id(value) for value in native.state}
        adapter = digest({name: sha256(tensor_bytes(value)).hexdigest() for name, value in named})
        require(type(native) is torch.optim.AdamW and len(groups) == 1 and len(named) == len(ids) == 1120
                and ids == {id(value) for value in groups[0]["params"]} == state_ids
                and len(groups[0]["params"]) == 1120 and all("lora_" in name for name, _ in named)
                and {int(slot["step"].item()) for slot in native.state.values()} == {3}
                and step == self.step == 3 and scheduler.state_dict()["last_epoch"] == 3
                and scheduler.state_dict()["_step_count"] == 4
                and groups[0]["lr"] == 1e-4 and scheduler.get_last_lr() == [1e-4]
                and adapter == bundle["adapter"], "EXACT_NATIVE_CP3_ADAMW_SCHEDULER_ADAPTER_RESTORE")
        rng = cp4.verify_restored_rng(torch, np, accelerator, loader)
        sampler = cp4.install_sampler(torch, np, accelerator, raw_loader, loader, generator, bundle)
        self.expected_projection = bundle["projection"]
        exclusive(self.out / "cp3-restore.json", dict(global_step=3, adamw_slot_count=1120,
                  adapter_SHA256=adapter, scheduler_last_epoch=3, applied_lr=groups[0]["lr"],
                  original_result_SHA256=cp4.CP3_RESULT, continuity_SHA256=cp4.EVIDENCE_FILES["continuity.json"],
                  rng=rng, sampler=sampler))

    def before_vae(self, batch, transform, step, epoch, first_epoch, resume_step, index):
        import torch

        require(self.step == 3 and not self.views and not hasattr(self, "first_projection")
                and (step, epoch, first_epoch, resume_step, index) == (3, 1, 1, 0, 0),
                "EXACT_ONE_NEW_EPOCH1_BATCH_BEFORE_VAE")
        pixels = batch["pixel_values"].detach().cpu()
        role = match_native_view(self.data, pixels, transform, torch.equal)
        projection = cp4.project(torch, batch, pixels, role, tensor_bytes)
        require(projection == self.expected_projection, "EXACT_3755_VIEW00_COMPLETE_PRODUCTION_PROJECTION")
        self.first_projection = projection
        exclusive(self.out / "first-input-before-vae.json", dict(projection=projection, target_step=4,
                  epoch=epoch, resume_skip=resume_step, index=index))

    def after_schedule(self, scheduler):
        require(self.step == 4 and scheduler.state_dict()["last_epoch"] == 4
                and scheduler.state_dict()["_step_count"] == 5 and scheduler.get_last_lr() == [1e-4],
                "EXACT_NATIVE_STEP4_SCHEDULER_ADVANCE")

    def before_cp4_save(self, global_step, accelerator):
        import torch

        require(global_step == self.step == 4 and accelerator.step == 1
                and not accelerator.gradient_state.end_of_dataloader, "EXACT_PRE_SAVE_ACCELERATE_COUNTER_ONE")
        exclusive(self.out / "cp4-before-save.json", dict(global_step=4, accelerator_step=accelerator.step,
                  device_rng_SHA256=sha256(tensor_bytes(torch.cuda.get_rng_state(0))).hexdigest(),
                  CPU_rng_SHA256=sha256(tensor_bytes(torch.get_rng_state())).hexdigest()))


def digest(mapping):
    return sha256(json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
