"""Exact CP3 and .3755 inputs for the single native ratchet continuation."""
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import random
import stat


REQUEST = "9feb64c3695e4ef4a235d424e1e28417"
ORIGINAL = "f3c01f22ebec466c84531a4f0fae8b99"
CPU_PROBE = "ecffc5fc811d423097a794a0ed4e27a0"
CPU_SCOPE = "ac64f315b2214cd6bae62c76f670a60d"
CP3_RESULT = "5e02d4b135b8b2bf3b5f345aa798528f42edb4de0c50a37d9932f0f9d1fd257c"
CP3_LOGICAL_ADAPTER = "73082194f13bf8f10591d5d457c0f4896562229e10940fdcbb4a74016b52c05d"
CP3_SHAPES = "2e20106e7540ce1d6c7adf69a1dc7d43b548fd886c9f94360d0d359bedc47d05"
CP3_FILES = {
    "optimizer.bin": (24169027, "035e8d0744efc5e1079a4c473dc0879a09ecfcf27dbe27d70e0ac665ee3e2f03"),
    "pytorch_lora_weights.safetensors": (11778368, "c32c062726e7454ced4776f60dbee3c3b4730a90eda6c2ba2f440e652206ca1b"),
    "random_states_0.pkl": (14821, "9343d6379913aaf68355d527d4688b73bfb576a3ea321bfc98f1e367b5728d52"),
    "scheduler.bin": (1401, "1ca1c10913997d7306a78ec0fff3dfbe74c260cb1264da7b8ec2d01eb7edd298"),
}
SOURCE = Path("/original-state/checkpoint-3")
EVIDENCE = Path("/sampler-proof")
EVIDENCE_FILES = {
    "continuity.json": "dff14327a61aa02cf84b78d2a754d049f25ecfe7350642022f837228f57cb8d4",
    "reference.json": "2bb6876b918bdc9c82af732d8728b96dd01ea84f974a124551ecbf8cee209a76",
    "unchanged.json": "48187ca4c8723914f5fe9494de6d67a7a33d4d65db9107032a90be57e00a0eac",
    "injected.json": "a0fac60c6a7a07cae2e47004e550b5e0aa70cb649defb38eb84790ff87ee19eb",
    "sampler-state.private.bin": "c7e941d0a34255ef9623b7f2164e7ddda2564339d9d2424fc17c15c5418dddcc",
}
ACCEL = Path("/usr/local/lib/python3.10/dist-packages/accelerate")
PROVIDERS = {
    "accelerator.py": "47088e0ab3bf21eec97e16afa14595e1db511f6ead9ab85c4eaa5f6f66fe5e61",
    "checkpointing.py": "1e934b935bfa308e902dbfa38961b4c4c4021dc62c7047d9fe43494469e73be6",
    "data_loader.py": "e08c5f5cd3f7a8b8aaece03ad51f1c37994e390faf47d368281ad49c31bc84d1",
}
FIELDS = {"role", "pixels", "tokens", "original_sizes", "crop_top_lefts"}
ROLE = "view-00-rgb.png"


def require(ok, error):
    if not ok:
        raise ValueError(error)


def pinned(path, digest, limit=64 << 10, extent=None, keep=True):
    identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
    a = path.lstat()
    require(path.resolve(strict=True) == path and stat.S_ISREG(a.st_mode)
            and 0 < a.st_size <= limit and (extent is None or a.st_size == extent), "EXACT_BOUNDED_CP4_INPUT")
    tag, pieces = sha256(), []
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
        b = os.fstat(stream.fileno())
        require(os.fstatvfs(stream.fileno()).f_flag & os.ST_RDONLY, "EXACT_READONLY_CP4_INPUT")
        count = 0
        while block := stream.read(1 << 20):
            count += len(block)
            require(count <= limit, "BOUNDED_CP4_INPUT_READ")
            tag.update(block)
            if keep:
                pieces.append(block)
        c = os.fstat(stream.fileno())
    require(identity(a) == identity(b) == identity(c) == identity(path.lstat())
            and count == a.st_size and tag.hexdigest() == digest, "EXACT_SAME_FD_CP4_INPUT")
    return b"".join(pieces)


def match_evidence(report, arms, state):
    reference, unchanged, injected = (arms[key] for key in ("reference", "unchanged", "injected"))
    require(report["request"] == CPU_PROBE and report["scope"] == CPU_SCOPE and report["step"] == "1194900.3755"
            and report["outcome"] == "MATCHED_NOMINAL_REFERENCE" and report["records"] == arms
            and report["actual_optimizer_updates"] == 0 and report["gpu_training_qualified"] is False
            and set(reference["first"]) == FIELDS and reference["first"] == injected["first"]
            and reference["first"]["role"] == ROLE and unchanged["first"]["role"] == "view-02-rgb.png"
            and reference["first"] != unchanged["first"]
            and [item["role"] for item in reference["exhausted_epoch0"]] ==
                ["view-02-rgb.png", "view-01-rgb.png", "view-00-rgb.png"]
            and len(state) == reference["generator_bytes"] == 5056
            and sha256(state).hexdigest() == EVIDENCE_FILES["sampler-state.private.bin"]
            == reference["generator_at_handoff"] == injected["generator_before_iterator"],
            "EXACT_3755_NOMINAL_CONTINUITY_AND_STATE")
    return reference["first"], injected["generator_binding"], injected["starting_private_generator"]


def binding():
    origin = json.loads(pinned(Path("/cp3-result.json"), CP3_RESULT))
    require(origin["request"] == ORIGINAL and origin["state"] == "NATIVE_RATCHET_CP3_PASS"
            and origin["actual_optimizer_updates"] == 2 and origin["nominal_steps"] == 25
            and origin["checkpoint_members"]["3"] ==
                {name: dict(bytes=size, SHA256=digest) for name, (size, digest) in CP3_FILES.items()}
            and {item.name for item in SOURCE.iterdir()} == set(CP3_FILES)
            and [item["global_step"] for item in origin["updates"]] == [2, 3],
            "EXACT_ORIGINAL_CP3_RESULT")
    for name, (size, digest) in CP3_FILES.items():
        pinned(SOURCE / name, digest, 64 << 20, size, keep=False)
    raw = {name: pinned(EVIDENCE / name, pin) for name, pin in EVIDENCE_FILES.items()}
    sampler = raw["sampler-state.private.bin"]
    witness, topology, fresh_generator = match_evidence(
        json.loads(raw["continuity.json"]),
        {arm: json.loads(raw[arm + ".json"]) for arm in ("reference", "unchanged", "injected")}, sampler)
    return dict(adapter=origin["updates"][-1]["after_SHA256"], projection=witness, state=sampler,
                topology=topology, fresh_generator=fresh_generator)


def runtime():
    import accelerate
    from accelerate import Accelerator
    from accelerate.checkpointing import load_accelerator_state
    from accelerate.data_loader import DataLoaderShard

    require(accelerate.__version__ == "1.14.0", "EXACT_NATIVE_ACCELERATE_VERSION")
    for fn, name in ((Accelerator.load_state, "accelerator.py"),
                     (load_accelerator_state, "checkpointing.py"), (DataLoaderShard.__iter__, "data_loader.py")):
        path = Path(inspect.getsourcefile(fn))
        require(path == ACCEL / name, "EXACT_IMPORTED_NATIVE_ACCELERATE_SOURCE")
        pinned(path, PROVIDERS[name], 256 << 10, keep=False)
    return DataLoaderShard


def snap(torch, np, accelerator, loader):
    spectrum = np.random.get_state()
    return (random.getstate(), (spectrum[0], spectrum[1].tobytes(), *spectrum[2:]),
            torch.get_rng_state().numpy().tobytes(), torch.cuda.get_rng_state(0).cpu().numpy().tobytes(),
            accelerator.step, loader.iteration, getattr(loader.batch_sampler.sampler, "epoch", None))


def install_sampler(torch, np, accelerator, raw, loader, generator, bundle):
    cls = runtime()
    sampler = loader.batch_sampler.sampler
    base = loader.base_dataloader
    synced = getattr(loader, "synchronized_generator", None)
    require(type(loader) is cls and loader.num_workers == 2 and len(loader) == 3 and
            raw.generator is raw.sampler.generator is sampler.generator is generator and
            base.batch_sampler is loader.batch_sampler and (synced is None or synced is generator) and
            (base.generator is None or base.generator is generator) and
            not accelerator.dataloader_config.use_stateful_dataloader and loader.iteration == 0,
            "EXACT_3755_PREPARED_PRODUCTION_DATALOADER_GRAPH")
    topology = dict(prepared_sampler_is_raw_sampler=sampler is raw.sampler,
                    synchronized_generator="same" if synced is generator else "none",
                    prepared_worker_seed_generator="same" if base.generator is generator else "none")
    require(topology == bundle["topology"] and
            sha256(generator.get_state().numpy().tobytes()).hexdigest() == bundle["fresh_generator"],
            "EXACT_3755_NATIVE_GENERATOR_START")
    approved = bundle["state"]
    before = snap(torch, np, accelerator, loader)
    generator.set_state(torch.frombuffer(bytearray(approved), dtype=torch.uint8))
    require(snap(torch, np, accelerator, loader) == before and generator.get_state().numpy().tobytes() == approved,
            "EXACT_ONLY_PRIVATE_SAMPLER_CHANGED")
    return dict(generator_binding=topology, state_SHA256=sha256(approved).hexdigest(),
                unchanged_global_CPU_GPU_RNG_and_loader_position=True, loader_iteration=loader.iteration,
                accelerator_step=accelerator.step)


def verify_restored_rng(torch, np, accelerator, loader):
    reconstruct = np.core.multiarray._reconstruct
    symbols = [(reconstruct, "numpy.core.multiarray._reconstruct"), (reconstruct, "numpy._core.multiarray._reconstruct"),
               np.ndarray, np.dtype, type(np.dtype("uint32"))]
    with torch.serialization.safe_globals(symbols):
        value = torch.load(SOURCE / "random_states_0.pkl", weights_only=True, map_location="cpu")
    require(set(value) == {"step", "random_state", "numpy_random_seed", "torch_manual_seed", "torch_cuda_manual_seed"}
            and type(value["torch_cuda_manual_seed"]) is list and len(value["torch_cuda_manual_seed"]) == 1
            and torch.cuda.is_initialized() and torch.cuda.current_device() == 0, "EXACT_CP3_NATIVE_RNG_SCOPE")
    python, numpy, cpu, hip, step, iteration, _ = snap(torch, np, accelerator, loader)
    saved_np = value["numpy_random_seed"]
    require((step, iteration, value["step"]) == (0, 0, 0) and python == value["random_state"]
            and numpy == (saved_np[0], saved_np[1].tobytes(), *saved_np[2:])
            and cpu == value["torch_manual_seed"].numpy().tobytes()
            and hip == value["torch_cuda_manual_seed"][0].numpy().tobytes(),
            "EXACT_NATIVELY_RESTORED_CPU_AND_VISIBLE_HIP_RNG")
    return dict(cpu_SHA256=sha256(cpu).hexdigest(), hip_ordinal0_SHA256=sha256(hip).hexdigest(),
                python_and_numpy_exact=True, accelerator_step=step)


def project(torch, batch, pixels, role, tensor_bytes):
    def item(value):
        return dict(shape=list(value.shape), dtype=str(value.dtype), SHA256=sha256(tensor_bytes(value)).hexdigest())

    require(tuple(pixels.shape) == (1, 3, 256, 256) and pixels.dtype == torch.float32
            and all(tuple(batch[key].shape) == (1, 77) and batch[key].dtype == torch.int64
                    for key in ("input_ids_one", "input_ids_two")), "EXACT_PRODUCTION_FIRST_BATCH_LAYOUT")
    return dict(role=role, pixels=item(pixels), tokens=[item(batch[key]) for key in ("input_ids_one", "input_ids_two")],
                crop_top_lefts=[list(value) for value in batch["crop_top_lefts"]],
                original_sizes=[list(value) for value in batch["original_sizes"]])
