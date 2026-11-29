"""Produce private native SDXL conditions for the three frozen ratchet views."""

from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import sys

from sdxl_domain_native_dual_clip_preflight import PROVIDER_SHA, TOWERS, pinned, require, training_functions
from sdxl_domain_native_vae_preflight import CONFIG, WEIGHTS, regular_pin


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
IN = ROOT / "incoming"
IMAGES = ROOT / "results/sdxl-cc0-ratchet-native-imagefolder-5a239b8df9b0458e81ce85ab2245b84a/imagefolder"
PROVIDER = IN / "SDXL-style18-apache-new-candidate-b3e855-v1/examples/text_to_image/train_text_to_image_lora_sdxl.py"
TOKENIZERS = IN / "sdxl-dual-tokenizer-toolchest-4fd51d9d4754419faefebc46653c9b9f"
TOWER_ROOTS = (IN / "sdxl-text-encoder-official-4621659-v1", IN / "sdxl-text-encoder-2-official-4621659-v1")
VAE = IN / "sdxl-vae-official-4621659-abe87f3e68b84aed83a7b887e138bd32/vae"
INPUTS = (
    ("view-00-rgb.png", 4372, "1c52c371d7406be2fda062383b8a5ddd303a9cd1756b64589f39036da44b4631"),
    ("view-01-rgb.png", 4762, "2dfe127199706a25910d97297fc9bfda4058b14096764f7d75a47e8571b39f76"),
    ("view-02-rgb.png", 4335, "db14b52720c1c1dbdcf9510e8cd52afb072016c2cc43a05f0bc5a8ec4415050c"),
)
METADATA = "d7373fbc49de2e5f6c03794c875b0078c28c6dd823e9350083146056a4c7afc0"
CAPTION = "6560d18fd22e41b5a61833b04cd9a45c9b94701cb8d0439de10bbf6f468cbb05"
SEED = 261128


def identity(value):
    return sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()


def entry(output):
    parent = os.environ.get("SLURM_JOB_ID")
    step = os.environ.get("SLURM_STEP_ID", "")
    require(parent == "1103606" and step.isdecimal() and socket.gethostname().split(".")[0] == "f13r1n19"
            and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
            and all(os.environ.get(name) == "-1" for name in (
                "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")), "Expected isolated zero-DCU step")
    source = pinned(PROVIDER, PROVIDER_SHA, 256 << 10, keep_bytes=True)
    meta = pinned(IMAGES / "metadata.jsonl", METADATA, 4096, exact_size=330, keep_bytes=True)
    rows = [json.loads(line) for line in meta.splitlines()]
    require(len(rows) == 3 and all(set(row) == {"file_name", "text"} for row in rows)
            and [row["file_name"] for row in rows] == [item[0] for item in INPUTS]
            and all(sha256(row["text"].encode()).hexdigest() == CAPTION for row in rows),
            "Training asset IDs or caption differ")
    for name, size, expected in INPUTS:
        pinned(IMAGES / name, expected, size, exact_size=size)
    for root, tower in zip(TOWER_ROOTS, TOWERS, strict=True):
        for name, (size, expected) in zip(("config.json", "model.safetensors"), tower, strict=True):
            pinned(root / name, expected, size, exact_size=size)
    for name, (size, expected) in (("config.json", CONFIG), ("diffusion_pytorch_model.safetensors", WEIGHTS)):
        require((VAE / name).stat().st_size == size, "VAE size differs")
        regular_pin(VAE / name, expected, size)

    import torch
    from PIL import Image
    from diffusers import AutoencoderKL
    from safetensors.torch import save
    from torchvision.transforms import Compose, Normalize, ToTensor
    from transformers import AutoTokenizer, CLIPTextModel, CLIPTextModelWithProjection

    torch.set_num_threads(4)
    tokenize, encode = training_functions(source, torch)
    tokenizers = [AutoTokenizer.from_pretrained(str(TOKENIZERS / name), local_files_only=True, use_fast=False)
                  for name in ("tokenizer", "tokenizer_2")]
    require(all(type(t).__name__ == "CLIPTokenizer" and t.model_max_length == 77 for t in tokenizers),
            "Expected the two original CLIP tokenizers")
    tokens = [tokenize(t, [rows[0]["text"]]) for t in tokenizers]
    require(all(t.dtype == torch.int64 and tuple(t.shape) == (1, 77) for t in tokens), "Token metadata differs")
    towers = []
    for cls, root in zip((CLIPTextModel, CLIPTextModelWithProjection), TOWER_ROOTS, strict=True):
        tower, load = cls.from_pretrained(str(root), local_files_only=True, use_safetensors=True,
                                          torch_dtype=torch.float32, output_loading_info=True)
        require(not any(load.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")),
                "SDXL text tower did not load exactly")
        towers.append(tower.eval().requires_grad_(False))
    require(tuple(t.config.hidden_size for t in towers) == (768, 1280)
            and towers[1].config.projection_dim == 1280, "SDXL tower layout differs")
    with torch.inference_mode():
        sequence, pooled = encode(towers, None, None, text_input_ids_list=tokens)
    del towers
    require(tuple(sequence.shape) == (1, 77, 2048) and tuple(pooled.shape) == (1, 1280), "Text conditions differ")
    vae = AutoencoderKL.from_pretrained(str(VAE), local_files_only=True, use_safetensors=True).eval().requires_grad_(False)
    require(vae.config.scaling_factor == 0.13025 and vae.config.force_upcast is True, "VAE configuration differs")
    preprocess = Compose([ToTensor(), Normalize([0.5], [0.5])])
    latents = []
    artifacts = []
    with torch.inference_mode():
        for name, size, expected in INPUTS:
            blob = pinned(IMAGES / name, expected, size, exact_size=size, keep_bytes=True)
            with Image.open(BytesIO(blob), formats=("PNG",)) as image:
                require(image.size == (256, 256) and image.mode == "RGB", "Unfrozen image geometry")
                pixels = preprocess(image).unsqueeze(0).contiguous()
            posterior = vae.encode(pixels).latent_dist
            generator = torch.Generator(device="cpu").manual_seed(SEED)
            latent = (posterior.sample(generator=generator) * vae.config.scaling_factor).contiguous()
            require(tuple(latent.shape) == (1, 4, 32, 32), "Native latent shape differs")
            latents.append(latent)
            artifacts.append(dict(name=name, image_SHA256=expected, latent_SHA256=identity(latent)))
    require(len({row["latent_SHA256"] for row in artifacts}) == 3, "Distinct views need distinct latents")
    fields = dict(sequence=sequence.contiguous(), pooled=pooled.contiguous(), latents=torch.cat(latents).contiguous())
    require(not torch.cuda.is_initialized() and all(t.device.type == "cpu" and t.dtype == torch.float32
            and bool(torch.isfinite(t).all()) and torch.count_nonzero(t).item() > 0 for t in fields.values()),
            "Condition tensors must be finite nonzero CPU FP32")
    raw = save(fields)
    with output.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return dict(step=parent + "." + step, actual_DCU=0, training_rows=3, caption_rows=1, native_text_towers=2,
                native_vae_encodes=3, input_metadata_SHA256=METADATA, rows=artifacts, seed=SEED,
                versions={package: version(package) for package in ("torch", "diffusers", "transformers", "torchvision")},
                conditions={name: dict(shape=list(t.shape), SHA256=identity(t)) for name, t in fields.items()},
                private_cache=dict(bytes=len(raw), SHA256=sha256(raw).hexdigest()), optimizer_updates=0)


if __name__ == "__main__":
    require(len(sys.argv) == 2, "Expected the exact private output path")
    print(json.dumps(entry(Path(sys.argv[1])), sort_keys=True, allow_nan=False), flush=True)
