"""Exercise the first-update asset loader and native HY Motion pipeline on zero cards."""
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import re
import resource
import socket
import sys
import time

import worker
from sealed_pipeline import CONDITIONING, load_publisher_pipeline


QUALIFIED = Path("/qualified")
SOURCE = Path("/hymotion-src")
WEIGHTS = Path("/weights")
DATA = Path("/data/training-data-manifest.json")
CHECKER_PIN = "a5392b7ddb6b4e9b2bbea38ed90f89d3f6e75adcd2ebdf2672d39657192697ed"
SPEC_PIN = "6b4d8a42486c7c4eb38a9addaa58bcf57377b735acf2fda2a704c85c65a1ef58"
FRAMEWORK_PIN = "50df5507dfe61dc7e1da3b1cba98a407e50920777e650f9b8b0493cb1a3b7797"
MASKS = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


def site():
    step = os.environ.get("SLURM_STEP_ID", "")
    if (not step.isdecimal() or os.environ.get("SLURM_JOB_ID") != "1103606"
            or socket.gethostname().split(".")[0] != "f13r1n14"
            or os.environ.get("SLURM_CPUS_PER_TASK") != "4"
            or os.environ.get("SLURM_STEP_GPUS") not in (None, "", "(null)")
            or not all(os.environ.get(n) == "-1" for n in MASKS)
            or not any(f"/job_1103606/step_{step}/" in row + "/"
                       for row in Path("/proc/self/cgroup").read_text().splitlines())):
        raise RuntimeError("EXACT_ZERO_GRES_STEP")
    return "1103606." + step


def pinned(path, sha, size=None):
    raw = path.read_bytes()
    if (path.resolve(strict=True) != path or not os.statvfs(path).f_flag & os.ST_RDONLY
            or sha256(raw).hexdigest() != sha or size is not None and len(raw) != size):
        raise ValueError("PINNED_READONLY_MEMBER_MISMATCH")
    return raw


def probe(report):
    framework = QUALIFIED / "framework"
    expected = json.loads(pinned(QUALIFIED / "FRAMEWORK_SUBSET.json", FRAMEWORK_PIN))
    for name, spec in expected["files"].items():
        pinned(framework / name, spec["SHA256"], spec["bytes"])
    checker = framework / "tools/hygon_hymotion_meta_check.py"
    raw = pinned(checker, CHECKER_PIN, 11306)
    module_spec = importlib.util.spec_from_file_location("qualified_hymotion_checker", checker)
    checks = importlib.util.module_from_spec(module_spec)
    exec(compile(raw, str(checker), "exec"), vars(checks))
    spec = json.loads(pinned(QUALIFIED / "META_SPEC.json", SPEC_PIN))
    verified = checks.verify_sources(SOURCE, spec["upstream_files"])
    assets = json.loads(pinned(Path("/bundle/ASSETS.json"), os.environ["HY_ASSET_MANIFEST_SHA256"]))
    for name, pin in assets.items():
        pinned(SOURCE / name, pin["SHA256"], pin["bytes"])
    variant = WEIGHTS / "HY-Motion-1.0"
    config = pinned(variant / "config.yml", worker.MODEL_CONFIG_SHA, 956)
    pinned(DATA, worker.INPUT_MANIFEST_SHA, 575)
    if not all(p.is_dir() and p.resolve(strict=True) == p for p in (Path("/qwen"), Path("/clip"))):
        raise ValueError("TEXT_PROVIDER_MOUNT_REQUIRED")

    import torch
    import yaml

    if torch.version.hip != "6.3.26113" or torch.cuda.is_initialized():
        raise RuntimeError("EXACT_FIRST_UPDATE_RUNTIME")
    if os.environ.get("HY_EXPECT_TORCHDIFFEQ"):
        import torchdiffeq

        version = importlib.metadata.version("torchdiffeq")
        provider = Path(torchdiffeq.__file__).resolve()
        if (version != os.environ["HY_EXPECT_TORCHDIFFEQ"]
                or not provider.is_relative_to("/project-dependencies/torchdiffeq")
                or not os.statvfs(provider).f_flag & os.ST_RDONLY):
            raise ValueError("EXACT_READONLY_TORCHDIFFEQ_PROVIDER")
        report.update(torchdiffeq_version=version, scipy_version=importlib.metadata.version("scipy"))

    def no_device(*_args, **_kwargs):
        raise RuntimeError("ZERO_CARD_PROBE_FORBIDS_DEVICE_CONTEXT")

    torch.cuda._lazy_init = no_device
    torch.set_num_threads(4)
    sys.path.insert(0, str(SOURCE))
    native = yaml.safe_load(config)
    backend, projection = worker.load_backend(framework / "generation/src", Path("/output/projected_backend.py"))
    report.update(phase="READ_ORIGINAL_B10_CACHE", projected_backend_SHA256=projection)
    recipe = worker.recipe(DATA, Path("/qwen"), Path("/clip"))
    samples, binding = backend._load_hy_motion_training_data(recipe, torch)
    if (len(samples) != 1 or tuple(samples[0]["motion"].shape) != (128, 201)
            or samples[0]["sample_id"] != worker.SAMPLE or not torch.isfinite(samples[0]["motion"]).all().item()):
        raise ValueError("EXACT_REAL_B10_CACHE")
    report.update(phase="BUILD_ORIGINAL_MOTION_FLOW_PIPELINE", native_cache_rows=1, native_cache_frames=binding["frames"])
    options = dict(native["train_pipeline_args"], mean_std_dir=str(SOURCE / "stats"), train_frames=128,
                   random_generator_on_gpu=False)
    with checks.without_optional_gpu_extensions(), backend._working_directory(SOURCE):
        from hymotion.utils.loaders import load_object
        pipeline = load_object(native["train_pipeline"], options,
                               network_module=native["network_module"], network_module_args=native["network_module_args"])
        pipeline.to(device="cpu", dtype=torch.bfloat16)
        report["phase"] = "RESTRICTED_COMPLETE_PIPELINE_CHECKPOINT"
        load_publisher_pipeline(pipeline, variant / "latest.ckpt", torch)
    transformer = pipeline.motion_transformer
    state = transformer.state_dict()
    if len(state) != 422 or torch.cuda.is_initialized() or hasattr(pipeline, "text_encoder"):
        raise ValueError("EXACT_CPU_FULL_PIPELINE_IDENTITY")
    for name in CONDITIONING:
        if not torch.isfinite(pipeline.state_dict()[name]).all().item():
            raise ValueError("FINITE_NATIVE_CONDITIONING")
    for name, mod in sys.modules.items():
        if name.startswith("hymotion.") and getattr(mod, "__file__", None):
            path = Path(mod.__file__).resolve()
            member = path.relative_to(SOURCE).as_posix()
            if worker.digest(path) != verified.get(member):
                raise ValueError("EXACT_IMPORTED_UPSTREAM_MODULES")
    report.update(passed=True, phase="COMPLETE", exact_motion_state_keys=len(state),
                  conditioning_tensors=len(CONDITIONING), pipeline=type(pipeline).__name__,
                  native_state_dtypes=dict(Counter(str(v.dtype) for v in state.values())))


if __name__ == "__main__":
    request = sys.argv[1]
    if not re.fullmatch("[a-f0-9]{32}", request):
        raise ValueError("EXACT_REQUEST")
    began = time.monotonic()
    result = dict(request=request, step=site(), GPU=0, passed=False, phase="START",
                  native_forwards=0, optimizer_updates=0, training_ready=False)
    try:
        with redirect_stdout(sys.stderr):
            probe(result)
    except (OSError, ImportError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        message = str(exc)
        result["failure"] = message if re.fullmatch("[A-Z0-9_]+", message) else type(exc).__name__
        result["failure_SHA256"] = sha256(message.encode("utf-8", "replace")).hexdigest()
    result.update(seconds=time.monotonic() - began, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
    sys.exit(0 if result["passed"] else 2)
