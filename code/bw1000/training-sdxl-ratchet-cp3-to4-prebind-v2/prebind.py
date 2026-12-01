"""Observe the first resumed SDXL CP3 exposure through the original native loader."""
import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import runpy
import socket
import stat
from types import SimpleNamespace

from device_boundary import CPUDeviceBoundary


TRAINER_SHA = "b3e85543eaeeb42edd67dca0ffbc54391e4d8fa33b44aa1522e24b31ffc6c7bd"
CP3_RESULT = "5e02d4b135b8b2bf3b5f345aa798528f42edb4de0c50a37d9932f0f9d1fd257c"
ORIGINAL = "f3c01f22ebec466c84531a4f0fae8b99"
ACCEL = Path("/usr/local/lib/python3.10/dist-packages/accelerate")
ACCELERATOR_SHA = "47088e0ab3bf21eec97e16afa14595e1db511f6ead9ab85c4eaa5f6f66fe5e61"
MEMBERS = {"optimizer.bin", "pytorch_lora_weights.safetensors", "random_states_0.pkl", "scheduler.bin"}
PROVIDERS = {
    "__init__.py": (1555, "79eabeeaf005b8b0f98dc833610e8c073f33e9653f3630c4ed22c30808052d27"),
    "accelerator.py": (197583, ACCELERATOR_SHA),
    "checkpointing.py": (14472, "1e934b935bfa308e902dbfa38961b4c4c4021dc62c7047d9fe43494469e73be6"),
    "data_loader.py": (66830, "e08c5f5cd3f7a8b8aaece03ad51f1c37994e390faf47d368281ad49c31bc84d1"),
}
CP3_PINS = {
    "optimizer.bin": (24169027, "035e8d0744efc5e1079a4c473dc0879a09ecfcf27dbe27d70e0ac665ee3e2f03"),
    "pytorch_lora_weights.safetensors": (11778368, "c32c062726e7454ced4776f60dbee3c3b4730a90eda6c2ba2f440e652206ca1b"),
    "random_states_0.pkl": (14821, "9343d6379913aaf68355d527d4688b73bfb576a3ea321bfc98f1e367b5728d52"),
    "scheduler.bin": (1401, "1ca1c10913997d7306a78ec0fff3dfbe74c260cb1264da7b8ec2d01eb7edd298"),
}
PAST_ROLES = ["view-02-rgb.png", "view-01-rgb.png", "view-00-rgb.png"]
SEED = 20260911
PIPELINE_SHA = "b0a2515ad9a6422d83991788f6af7749bc50812ad0b4e028e52b86350c519175"
INPUT_HELPER = Path("/original-scope/ratchet_input.py")
INPUT_HELPER_SHA = "545535a1ad65382c5aeccbf7f62df39aa9c6ad8bc13bbe4ae2edf80b312dccf0"
PARENT, NODE = "1194900", "f13r3n03"
FAILED_PROBE = "1ab43f3849994fc4a7611d4c461f1841"
FAILED_PROSPECTIVE_SCOPE = "627a8fb379894bc3b2137078292d4ed5"
NONREPLAY = {ORIGINAL, FAILED_PROBE, FAILED_PROSPECTIVE_SCOPE}
MINIMUM_STEP_EXCLUSIVE = 3753


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def binding(path, expected, maximum=128 << 10, keep=True, readonly=True):
    named = path.lstat()
    identity = lambda item: (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns)
    require(path.resolve(strict=True) == path and stat.S_ISREG(named.st_mode)
            and 0 < named.st_size <= maximum, "EXACT_CANONICAL_BOUNDED_CP4_ARTIFACT")
    digest, chunks = sha256(), []
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as handle:
        first = os.fstat(handle.fileno())
        require(not readonly or os.fstatvfs(handle.fileno()).f_flag & os.ST_RDONLY, "EXACT_READONLY_CP4_ARTIFACT")
        count = 0
        while data := handle.read(1 << 20):
            count += len(data)
            require(count <= maximum, "EXACT_ARTIFACT_BYTE_BOUND")
            digest.update(data)
            if keep:
                chunks.append(data)
        last = os.fstat(handle.fileno())
    require(identity(named) == identity(first) == identity(last) == identity(path.lstat())
            and count == named.st_size, "EXACT_UNCHANGED_CP4_ARTIFACT")
    result = dict(bytes=count, SHA256=digest.hexdigest())
    require(result == expected if type(expected) is dict else result["SHA256"] == expected,
            "EXACT_EXPECTED_CP4_ARTIFACT_PIN")
    return b"".join(chunks), result


def cp3_inventory(raw):
    require(sha256(raw).hexdigest() == CP3_RESULT, "EXACT_ORIGINAL_3597_NATIVE_RESULT")
    value = json.loads(raw)
    result = value["checkpoint_members"]["3"]
    require(value["request"] == ORIGINAL and value["state"] == "NATIVE_RATCHET_CP3_PASS"
            and value["actual_optimizer_updates"] == 2 and value["nominal_steps"] == 25
            and result == {name: dict(bytes=size, SHA256=digest) for name, (size, digest) in CP3_PINS.items()},
            "EXACT_FOUR_CP3_FILES_FROM_ORIGINAL_WRITER")
    require([row["consumed_role"] for row in value["updates"]] == PAST_ROLES[1:],
            "EXACT_ORIGINAL_FIRST_EPOCH_2_AND_3")
    return result


def extract(raw):
    require(sha256(raw).hexdigest() == TRAINER_SHA, "EXACT_STOCK_3597_DIFFUSERS_TRAINER")
    text = raw.decode()
    anchors = ("    if args.dataset_name is not None:", "    # Scheduler and math around the number of training steps.")
    start = text.index(anchors[0], text.index("# Get the datasets:"))
    stop = text.index(anchors[1], start)
    native = text[start:stop]
    tokenizer, = (item for item in ast.parse(text).body if isinstance(item, ast.FunctionDef)
                  and item.name == "tokenize_prompt")
    tokens = ast.get_source_segment(text, tokenizer)
    require(native.count("genmlu_generator = torch.Generator().manual_seed(args.seed)") == 1
            and native.count("shuffle=True") == 1 and native.count("num_workers=args.dataloader_num_workers") == 1
            and "train_dataloader = accelerator.prepare" not in native, "EXACT_ORIGINAL_TWO_WORKER_DATA_LOADER_SOURCE")
    signature = ("def make(args, accelerator, tokenizer_one, tokenizer_two, load_dataset, DATASET_NAME_MAPPING,"
                 " transforms, crop, np, random, torch, os):\n")
    return tokens + "\n\n" + signature + native + "    return train_dataloader, genmlu_generator, train_dataset, train_transforms, train_crop, train_resize\n"


def fresh_epoch(global_step, batches, accumulation):
    require((global_step, batches, accumulation) == (3, 3, 1), "EXACT_CROSS_THREE_VIEW_NATIVE_EPOCH")
    return global_step // batches, global_step % batches * accumulation


def wire(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def fingerprint(torch, tensor):
    value = tensor.detach().cpu().contiguous()
    return dict(shape=list(value.shape), dtype=str(value.dtype),
                SHA256=sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())


def project(torch, batch, work, transform, match):
    pixels = batch["pixel_values"]
    tok1, tok2 = batch["input_ids_one"], batch["input_ids_two"]
    require(pixels.dtype == torch.float32 and list(pixels.shape) == [1, 3, 256, 256]
            and all(token.dtype == torch.int64 and list(token.shape) == [1, 77] for token in (tok1, tok2))
            and batch["original_sizes"] == [(256, 256)] and batch["crop_top_lefts"] == [(0, 0)],
            "EXACT_NATIVE_THREE_VIEW_TRANSFORM")
    return dict(role=match(work, pixels.detach().cpu(), transform, torch.equal),
                pixels=fingerprint(torch, pixels), tokens=[fingerprint(torch, tok1), fingerprint(torch, tok2)],
                original_sizes=[[256, 256]], crop_top_lefts=[[0, 0]])


def zero_scope():
    number = os.environ.get("SLURM_STEP_ID", "")
    require(number.isdecimal() and int(number) > MINIMUM_STEP_EXCLUSIVE and os.environ.get("SLURM_JOB_ID") == PARENT
            and socket.gethostname().split(".")[0] == NODE and os.getuid() == 154459
            and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
            and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0", "(null)")
            and all(os.environ.get(name) == "-1" for name in
                    ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
            and re.search(rf"/job_{PARENT}(?:\.scope)?/step_{number}(?:\.scope)?(?:/|$)",
                          Path("/proc/self/cgroup").read_text(), re.M), "EXACT_NEW_MASKED_ZERO_GRES_CP4_PREBIND")
    return PARENT + "." + number


def load_rng(torch, np, path):
    torch.serialization.clear_safe_globals()
    rebuild = np.core.multiarray._reconstruct
    symbols = [(rebuild, "numpy.core.multiarray._reconstruct"), (rebuild, "numpy._core.multiarray._reconstruct"),
               np.ndarray, np.dtype, type(np.dtype("uint32"))]
    with torch.serialization.safe_globals(symbols):
        rng = torch.load(path, map_location="cpu", weights_only=True)
    require(not torch.serialization.get_safe_globals()
            and set(rng) == {"step", "random_state", "numpy_random_seed", "torch_manual_seed", "torch_cuda_manual_seed"}
            and type(rng["step"]) is int and rng["step"] == 0 and len(rng["torch_cuda_manual_seed"]) == 1,
            "EXACT_CP3_PREEXISTING_ACCELERATE_RNG_COUNTER_AND_KEYS")
    return rng


def verify_pipeline_tokenizers(pipeline, path, pin):
    require(pin == PIPELINE_SHA, "EXACT_3597_PIPELINE_MANIFEST")
    raw, _ = binding(path, pin, 64 << 10)
    manifest = json.loads(raw)
    entries = {name: record for name, record in manifest.items() if name.startswith(("tokenizer/", "tokenizer_2/"))}
    require({name.partition("/")[0] for name in entries} == {"tokenizer", "tokenizer_2"},
            "EXACT_TWO_OFFICIAL_SDXL_TOKENIZER_TREES")
    for sector in ("tokenizer", "tokenizer_2"):
        actual = {str(item.relative_to(pipeline)) for item in (pipeline / sector).iterdir()}
        require(actual == {name for name in entries if name.startswith(sector + "/")}, "EXACT_TOKENIZER_MEMBER_SET")
    for name, stamp in entries.items():
        binding(pipeline / name, stamp, 4 << 20, keep=False)


def run(args):
    step = zero_scope()
    require(re.fullmatch("[a-f0-9]{32}", args.request) and args.request not in NONREPLAY
            and re.fullmatch("[a-f0-9]{32}", args.scope) and args.scope not in NONREPLAY | {args.request}
            and args.checkpoint == Path("/original-state/checkpoint-3")
            and {item.name for item in args.checkpoint.iterdir()} == MEMBERS,
            "EXACT_NEW_CP4_PROBE_AND_MOUNTED_CP3")
    raw, _ = binding(args.original_result, CP3_RESULT, 128 << 10)
    members = cp3_inventory(raw)
    for name, pin in members.items():
        binding(args.checkpoint / name, pin, 64 << 20, keep=False)
    trainer, _ = binding(args.trainer, TRAINER_SHA)
    binding(INPUT_HELPER, INPUT_HELPER_SHA, 16 << 10, keep=False)
    verified = {name: binding(ACCEL / name, dict(bytes=extent, SHA256=pin),
                              256 << 10, keep=False)[1] for name, (extent, pin) in PROVIDERS.items()}
    verify_pipeline_tokenizers(args.pipeline, args.pipeline_manifest, args.pipeline_manifest_sha)
    require(args.work.is_absolute() and args.work.parent.resolve(strict=True) == args.work.parent,
            "EXACT_OWNER_PROBE_PRIVATE_SCRATCH_BASE")
    require(args.input.resolve(strict=True) == args.input and os.statvfs(args.input).f_flag & os.ST_RDONLY,
            "EXACT_READONLY_ORIGINAL_THREE_RATCHET_VIEWS")
    args.work.mkdir(mode=0o700)
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HOME=str(args.work / "hf"), HF_DATASETS_CACHE=str(args.work / "datasets"),
                      HOME=str(args.work), XDG_CACHE_HOME=str(args.work / "cache"))
    import numpy as np
    import torch
    import accelerate
    from accelerate import Accelerator
    from accelerate.checkpointing import load_accelerator_state
    from accelerate.data_loader import DataLoaderShard
    from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration
    from datasets import load_dataset
    from torchvision import transforms
    from torchvision.transforms.functional import crop
    from transformers import AutoTokenizer
    import inspect
    helper = runpy.run_path(str(INPUT_HELPER))
    require(Path(accelerate.__file__) == ACCEL / "__init__.py"
            and [Path(inspect.getsourcefile(item)) for item in
                 (Accelerator.load_state, DataLoaderShard.__iter__, load_accelerator_state)] ==
            [ACCEL / name for name in ("accelerator.py", "data_loader.py", "checkpointing.py")]
            and accelerate.__version__ == "1.14.0" and torch.version.hip == "6.3.26113"
            and not torch.cuda.is_initialized(), "EXACT_IMPORTED_SAME_IMAGE_CPU_ACCELERATE_PROVIDERS")
    device_boundary = CPUDeviceBoundary(torch, Accelerator, load_accelerator_state, args.checkpoint)
    data = args.work / "input"
    helper["dataset"](args.input, data)
    match_native_view = helper["match_native_view"]
    tokenizers = [AutoTokenizer.from_pretrained(str(args.pipeline), subfolder=name, use_fast=False, local_files_only=True)
                  for name in ("tokenizer", "tokenizer_2")]
    opts = SimpleNamespace(dataset_name=None, train_data_dir=str(data), cache_dir=str(args.work / "data-cache"),
                           resolution=256, center_crop=True, random_flip=False, image_interpolation_mode="lanczos",
                           max_train_samples=None, genmlu_full_checkpoint=False, seed=SEED, debug_loss=False,
                           image_column="image", caption_column="text", train_batch_size=1, dataloader_num_workers=2)
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=1, mixed_precision="bf16",
                              project_config=ProjectConfiguration(project_dir=str(args.work)),
                              kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    require(accelerator.num_processes == 1 and accelerator.device.type == "cpu",
            "EXACT_MODEL_FREE_SINGLE_CPU_LOADER")
    env = {"__name__": "__main__"}
    exec(compile(extract(trainer), str(args.trainer), "exec"), env)
    def create():
        raw_loader, generator, train_dataset, normalize, center, resize = env["make"](
            opts, accelerator, *tokenizers, load_dataset, {}, transforms, crop, np, random, torch, os)
        loader = accelerator.prepare(raw_loader)
        require(type(loader) is DataLoaderShard and loader.num_workers == 2 and len(loader) == len(train_dataset) == 3
                and raw_loader.batch_size == loader.total_batch_size == 1
                and raw_loader.generator is raw_loader.sampler.generator is generator
                and not accelerator.dataloader_config.use_stateful_dataloader and loader.iteration == 0,
                "EXACT_ACTUAL_THREE_ROW_NONSTATEFUL_NATIVE_LOADER")
        return loader, generator, lambda image: normalize(center(resize(image)))

    loader, generator, transform = create()
    expected = load_rng(torch, np, args.checkpoint / "random_states_0.pkl")
    generator_before = fingerprint(torch, generator.get_state())
    require(not (accelerator._models or accelerator._optimizers or accelerator._schedulers),
            "EXACT_PROBE_ACCELERATE_LOADS_NO_MODEL_OR_OPTIMIZER")
    device_boundary.restore(accelerator)
    device_boundary.verify()
    live = np.random.get_state()
    ref = expected["numpy_random_seed"]
    require(accelerator.step == 0 and random.getstate() == expected["random_state"]
            and torch.equal(torch.get_rng_state(), expected["torch_manual_seed"])
            and live[0] == ref[0] and np.array_equal(live[1], ref[1]) and live[2:] == ref[2:]
            and fingerprint(torch, generator.get_state()) == generator_before
            and loader.iteration == 0 and not torch.cuda.is_initialized(),
            "EXACT_CPU_RNG_RESTORED_AND_GENERATOR_UNCHANGED")
    epoch, skip = fresh_epoch(3, len(loader), 1)
    def exposure(iterator, mapping):
        return project(torch, next(iterator), data, mapping, match_native_view)
    it = iter(loader)
    try:
        resumed = exposure(it, transform)
    finally:
        it.close()
    continuous, _, mapping = create()
    first = [project(torch, batch, data, mapping, match_native_view)["role"] for batch in continuous]
    require(first == PAST_ROLES, "EXACT_MODELFREE_REFERENCE_MATCHES_ORIGINAL_FIRST_EPOCH")
    it = iter(continuous)
    try:
        comparator = exposure(it, mapping)
    finally:
        it.close()
    device_evidence = device_boundary.verify()
    result = dict(probe_request=args.request, scope=args.scope, actual_zero_GRES_step=step, prior_CP3_request=ORIGINAL,
                  prior_CP3_members=members, provider_files=verified, prior_result_SHA256=CP3_RESULT,
                  nominal_steps=25, planned_optimizer_updates=0, actual_optimizer_updates=0, device_RNG_applied=False,
                  device_boundary=device_evidence, saved_accelerator_step=0, fresh_private_generator_after_restore=generator_before,
                  logical_epoch=epoch, skipped_batches=skip, index_in_loader=0, workers=2, planned_next_exposures=1,
                  resumed_first=resumed, uninterrupted_metadata_first=comparator,
                  uninterrupted_metadata_first_epoch=first, input_drift=resumed != comparator, gpu_training_qualified=False)
    out = args.work / "prebind.json"
    raw = wire(result)
    with out.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(dict(step=step, request=args.request, manifest_SHA256=sha256(raw).hexdigest(),
                          observed_resumed_role=resumed["role"], input_drift=result["input_drift"],
                          device_boundary=device_evidence, actual_optimizer_updates=0), sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    local = modes.add_parser("verify-source")
    local.add_argument("--trainer", type=Path, required=True)
    native = modes.add_parser("run")
    native.add_argument("--request", required=True)
    native.add_argument("--scope", required=True)
    native.add_argument("--pipeline-manifest-sha", required=True)
    for item in ("trainer", "checkpoint", "original-result", "input", "pipeline", "pipeline-manifest", "work"):
        native.add_argument("--" + item, type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "verify-source":
        result = extract(args.trainer.read_bytes())
        compile(result, "<actual-stock-native-loader>", "exec")
        print(json.dumps(dict(passed=True, native_loader_slice_SHA256=sha256(result.encode()).hexdigest(),
                              logical_epoch_and_skip=fresh_epoch(3, 3, 1), owner_ready=False), sort_keys=True))
    else:
        run(args)
