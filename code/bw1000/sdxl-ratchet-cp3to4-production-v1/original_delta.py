import ast
from hashlib import sha256
from sdxl_cc0_witness import require
TRAINER_SHA = "b3e85543eaeeb42edd67dca0ffbc54391e4d8fa33b44aa1522e24b31ffc6c7bd"
BACKEND_SHA = "1965014be6e0040ffb6ba033f491569c5530a8a8d665012b46247a5ff43ed5e7"

def replace_once(source, original, replacement):
    require(source.count(original) == 1, "NATIVE_SOURCE_ANCHOR_NOT_UNIQUE")
    return source.replace(original, replacement, 1)


def trainer_delta(raw):
    require(sha256(raw).hexdigest() == TRAINER_SHA, "ORIGINAL_DIFFUSERS_TRAINER_SHA")
    source = raw.decode()
    substitutions = (
        ("from pathlib import Path\n", "from pathlib import Path\nfrom sdxl_cc0_witness import Witness\n"),
        ("    # Make one log on every process with the configuration for debugging.\n",
         "    witness = Witness(args, accelerator)\n"
         "    # Make one log on every process with the configuration for debugging.\n"),
        ("                model_pred = unet(\n",
         "                witness.before_forward(\n"
         "                    batch, lambda image: train_transforms(train_crop(train_resize(image))),\n"
         "                    pixels=pixel_values, clean_latent=model_input, noise=noise,\n"
         "                    noisy_latent=noisy_model_input, timestep=timesteps, sequence=prompt_embeds,\n"
         "                    pooled=pooled_prompt_embeds, time_ids=add_time_ids,\n"
         "                )\n                model_pred = unet(\n"),
        ("                optimizer.step()\n                lr_scheduler.step()\n",
         "                witness.before_step(unet, optimizer, accelerator, loss, grad_norm, model_pred, target,\n"
         "                                    noise_scheduler.config.prediction_type)\n"
         "                optimizer.step()\n                witness.after_step(optimizer, accelerator)\n"
         "                lr_scheduler.step()\n"),
        ("            if global_step >= args.max_train_steps:\n                break\n\n        if accelerator.is_main_process:",
         "            if global_step == 1:\n                break\n\n        if global_step == 1:\n"
         "            break\n        if accelerator.is_main_process:"),
        ('        save_lora_weights(Path(args.output_dir) / "pytorch_lora_weights.safetensors")\n',
         '        save_lora_weights(Path(args.output_dir) / "pytorch_lora_weights.safetensors")\n'
         '        accelerator.end_training()\n        return\n'),
    )
    for original, replacement in substitutions:
        source = replace_once(source, original, replacement)
    ast.parse(source)
    return source.encode()


def backend_delta(raw):
    require(sha256(raw).hexdigest() == BACKEND_SHA, "ORIGINAL_COMMON_GENCUDA_BACKEND_SHA")
    source = raw.decode()
    source = replace_once(source, '    records = _records(metrics_path)\n',
                          '    records = _records(metrics_path)\n    expected = 1\n')
    source = replace_once(source, 'range(resume_step + 1, max_steps + 1)', 'range(1, 2)')
    source = replace_once(source, '"steps": max_steps,', '"steps": 1,')
    source = replace_once(source, '            "updates_per_second": 1.0 / statistics.median(seconds),\n', '')
    ast.parse(source)
    return source
