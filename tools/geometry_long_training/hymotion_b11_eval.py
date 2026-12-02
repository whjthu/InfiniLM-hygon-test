"""Compare the two verified HY-Motion CP2 adapters on the independent Male2 B11 take."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import sys
from time import perf_counter


PROMPT = {
    "prompt": "Walk forward and turn left by one hundred and thirty-five degrees.",
    "context_length": 15,
    "ids_SHA256": "01eb3420e43a18269197fde92ba61a5df36fb1cdf58381a21fa728ac2995f58e",
    "mask_SHA256": "bce86ee825f5a4303ef3aa3e7e7412333f95eeee2f1eafaf679ff209ebfd35e1",
}
TEXT_VECTOR = "7c318724bb7d2eb68cd8d2273167d62667170e471af5dd642287876b61b0f630"
TEXT_CONTEXT = "c51b9cb73207c538101fef6e563fbb9390d4f618923c5ab4e74c229834a75e26"
NATIVE_PIPE = "44ff059fc6bc810deb23d0841fc38e4d8cb3c10e6f6213dfef559b204cb50464"
NATIVE_TEXT_CHECK = "64a5eea0758d5357d92dcccc60088e8998d49c6c50933ea056cbc832d2e34481"
MODEL_CONFIG = "ed90095c0d6a8032520ebdd14a2294adb43a19916dd84d4751e36dcecb5c6427"
SEED = 20261202
ARMS = ("native", "half")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as stream:
        result = sha256()
        for block in iter(lambda: stream.read(4 << 20), b""):
            result.update(block)
    return result.hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")


def tensor_sha(tensor, torch):
    return sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def source_pair(path, expected):
    pair = path / "pair-result.json"
    require(file_sha(pair) == expected, "The exact two-arm result digest is required")
    value = json.loads(pair.read_bytes())
    require(value["step"] == "1103606.7180" and value["optimizer_updates"] == 2
            and value["native_cp2_reproduced"] and value["changed_adapter"]
            and set(value["arms"]) == set(ARMS), "Expected the verified original CP2 pair")
    for arm, rate in zip(ARMS, (1e-4, 5e-5)):
        receipt = value["arms"][arm]
        require(receipt["record"]["applied_lr"] == rate and receipt["record"]["global_step"] == 2
                and receipt["publication_binding"]["export_matches_cp2"]
                and receipt["publication_binding"]["journal_matches_cp2"]
                and file_sha(path / arm / "checkpoint-2/state.pt") == receipt["checkpoint_sha256"]
                and file_sha(path / arm / "adapter-final.safetensors") == receipt["adapter_sha256"],
                "Original CP2/adapter bytes or optimizer evidence differ")
    return value["arms"]


def condition(torch, orig_encode):
    from hymotion.network.text_encoders.text_encoder import HYTextModel
    model = HYTextModel(llm_type="qwen3", max_length_llm=128).eval().to(dtype=torch.bfloat16)
    vector, context, length, inputs = orig_encode(model, PROMPT, torch)
    require(tensor_sha(vector, torch) == TEXT_VECTOR and tensor_sha(context, torch) == TEXT_CONTEXT,
            "The actual B11 text tensors differ from the original CPU-native .5851 output")
    return {"text_vec_raw": vector.to("cuda"), "text_ctxt_raw": context.to("cuda"),
            "text_ctxt_raw_length": torch.tensor([length], device="cuda")}, inputs


def evaluate(args):
    import numpy as np
    import torch
    import yaml
    from gencuda.backends import hy_motion_training as backend
    from hymotion.pipeline import motion_diffusion
    from hymotion.utils.loaders import load_object
    from safetensors.torch import load_file
    from score_hymotion_accad_b11_development import load_reference, score
    from sealed_pipeline import load_publisher_pipeline

    require(torch.version.hip == "6.3.26113" and torch.cuda.device_count() == 1, "Expected one real DTK DCU")
    require(file_sha(Path(motion_diffusion.__file__)) == NATIVE_PIPE, "Native HY-Motion generator bytes differ")
    config_path = args.weights / "HY-Motion-1.0/config.yml"
    require(file_sha(config_path) == MODEL_CONFIG, "Publisher config bytes differ")
    reports = source_pair(args.pair, args.pair_sha)
    reference = load_reference(args.reference)
    require(file_sha(args.original_text) == NATIVE_TEXT_CHECK, "Original B11 text check bytes differ")
    orig_encode = runpy.run_path(str(args.original_text))["encode"]
    hidden, inputs = condition(torch, orig_encode)
    torch.manual_seed(SEED)
    config = yaml.safe_load(config_path.read_bytes())
    pipeline_args = dict(config["train_pipeline_args"], mean_std_dir=str(args.source / "stats"))
    pipeline = load_object(config["train_pipeline"], pipeline_args,
                           network_module=config["network_module"], network_module_args=config["network_module_args"])
    pipeline.to(device="cuda", dtype=torch.bfloat16)
    load_publisher_pipeline(pipeline, args.weights / "HY-Motion-1.0/latest.ckpt", torch)
    require((pipeline.train_frames, pipeline.validation_steps, pipeline.output_mesh_fps,
             pipeline.random_generator_on_gpu, pipeline._noise_scheduler_cfg.get("method")) == (360, 50, 30, False, "euler"),
            "Native sampler settings differ")
    backend._apply_lora(pipeline.motion_transformer, torch, 4, 8.0, ["qkv", "proj", "fc1", "fc2"])
    adapter = backend._canonical_adapter_parameters(pipeline.motion_transformer)
    pipeline.eval()
    expected_condition = {key: tensor_sha(value, torch) for key, value in hidden.items()}
    hashes, noises = {}, []
    original_noise = pipeline.noise_from_seeds

    def observe_noise(*args, **kwargs):
        tensor = original_noise(*args, **kwargs)
        require(tuple(tensor.shape) == (1, 360, 201), "Unexpected native Euler starting noise shape")
        noises.append(tensor_sha(tensor, torch))
        return tensor

    pipeline.noise_from_seeds = observe_noise
    for index, kind in enumerate(ARMS):
        cached = load_file(str(args.pair / kind / "adapter-final.safetensors"), device="cpu")
        require(cached.keys() == adapter.keys(), "Adapter parameter names differ from native LoRA topology")
        with torch.no_grad():
            for key, parameter in adapter.items():
                value = cached[key]
                require(value.shape == parameter.shape and value.dtype == parameter.dtype and bool(torch.isfinite(value).all()),
                        "Adapter shape, dtype or finite values differ")
                parameter.copy_(value)
        require(backend._adapter_sha(pipeline.motion_transformer) == reports[kind]["record"]["adapter_after"],
                "Device adapter does not match the original verified journal")
        begin = perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            motion = pipeline.generate(PROMPT["prompt"], [SEED], 128 / 30,
                                       cfg_scale=5.0, hidden_state_dict=hidden, length=128)
        torch.cuda.synchronize()
        latent = motion["latent_denorm"].detach().float().cpu().numpy()
        require(latent.shape == (1, 128, 201) and bool(np.isfinite(latent).all()), "Native output is incomplete")
        require(len(noises) == index + 1 and len(set(noises)) == 1
                and expected_condition == {key: tensor_sha(value, torch) for key, value in hidden.items()},
                "The two arms have different actual conditioning or starting noise")
        with (args.output / f"{kind}-latent-denorm.npy").open("xb") as stream:
            np.save(stream, latent[0], allow_pickle=False)
        hashes[kind] = dict(score=score(latent[0], reference), sampler_and_copy_seconds=perf_counter() - begin,
                            adapter_sha256=reports[kind]["adapter_sha256"])
        require(hashes[kind]["score"]["physical_bilateral_reference_intervals"] == 8,
                "Expected the frozen eight contact intervals")
        write(args.output / f"{kind}-result.json", hashes[kind])
    write(args.output / "pair-result.json", dict(step=f"{os.environ['SLURM_JOB_ID']}.{os.environ['SLURM_STEP_ID']}",
           development_take="Male2 B11", planned_arms=2, actual_arms=2, seed=SEED, condition_sha256=expected_condition,
           baseline_token_witness=inputs, initial_noise_sha256=noises[0], arms=hashes, optimizer_updates=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("pair", "weights", "source", "original-text", "reference", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--pair-sha", required=True)
    args = parser.parse_args()
    if re.fullmatch("[0-9a-f]{64}", args.pair_sha) is None:
        parser.error("Expected exact upstream two-arm receipt SHA256")
    args.output.mkdir(mode=0o700)
    write(args.output / "intent.json", dict(planned_arms=2, source_pair_SHA256=args.pair_sha, seed=SEED))
    evaluate(args)


if __name__ == "__main__":
    main()
