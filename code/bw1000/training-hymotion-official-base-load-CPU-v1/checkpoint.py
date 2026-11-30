"""Load the sealed publisher checkpoint into the qualified native Transformer on CPU."""
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import socket
import sys
import time
import zipfile


ORIGINAL = Path("/qualified")
WEIGHTS = Path("/weights")
SPEC_SHA = "6b4d8a42486c7c4eb38a9addaa58bcf57377b735acf2fda2a704c85c65a1ef58"
CHECKER_SHA = "a5392b7ddb6b4e9b2bbea38ed90f89d3f6e75adcd2ebdf2672d39657192697ed"
CONFIG_SHA = "ed90095c0d6a8032520ebdd14a2294adb43a19916dd84d4751e36dcecb5c6427"
PREFIX = "motion_transformer."
CONDITIONING = {"null_vtxt_feat": 768, "null_ctxt_input": 4096,
                "special_game_vtxt_feat": 768, "special_game_ctxt_feat": 4096}
NODE, PARENT = "f13r1n14", "1103606"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    return sha256(value).hexdigest()


def original_module():
    path = ORIGINAL / "framework/tools/hygon_hymotion_meta_check.py"
    raw = path.read_bytes()
    need(len(raw) == 11306 and digest(raw) == CHECKER_SHA, "ORIGINAL_META_CHECKER_SHA256_MISMATCH")
    spec = importlib.util.spec_from_file_location("qualified_hymotion_meta_check", path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(raw, str(path), "exec"), vars(module))
    return module


def assigned_step():
    step = os.environ.get("SLURM_STEP_ID", "")
    need(step.isdecimal() and os.environ.get("SLURM_JOB_ID") == PARENT and
         socket.gethostname().split(".")[0] == NODE and os.environ.get("SLURM_CPUS_PER_TASK") == "4" and
         not os.environ.get("SLURM_STEP_GPUS") and os.environ.get("SLURM_GPUS_ON_NODE") in ("0", "", None) and
         any({"job_" + PARENT, "step_" + step} <= set(line.split(":")[-1].split("/"))
             for line in Path("/proc/self/cgroup").read_text().splitlines()), "EXACT_ZERO_CARD_CPU_STEP")
    need(all(os.environ.get(name) == "-1" for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
         "ROCR_VISIBLE_DEVICES")), "EXACT_CPU_MASKS")
    return PARENT + "." + step


def verify_and_load(report):
    checker = original_module()
    spec = checker.pinned_json(ORIGINAL / "META_SPEC.json", SPEC_SHA)
    upstream = ORIGINAL / "upstream"
    verified = checker.verify_sources(upstream, spec["upstream_files"])
    config = (WEIGHTS / "config.yml").read_bytes()
    need(len(config) == 956 and digest(config) == CONFIG_SHA, "EXACT_SEALED_MODEL_CONFIG")
    import yaml
    native_config = yaml.safe_load(config)
    cls = spec["model_config"]["classes"]["network_module"]
    kwargs = spec["model_config"]["network_module_args"]
    need(native_config["network_module"] == cls and native_config["network_module_args"] == kwargs,
         "PUBLISHER_AND_QUALIFIED_META_ARCHITECTURE_DIFFER")
    report["phase"] = "CPU_NATIVE_TRANSFORMER_CONSTRUCTION"
    import torch
    from accelerate import init_empty_weights

    need(torch.version.hip == "6.3.26113" and not torch.cuda.is_initialized(), "EXACT_TARGET_RUNTIME")
    def no_device(*_args, **_kwargs):
        raise RuntimeError("CPU_ONLY_NO_DEVICE_CONTEXT")
    torch.cuda._lazy_init = no_device
    torch.set_num_threads(2)
    sys.path.insert(0, str(upstream))
    from hymotion.utils.loaders import load_object

    with init_empty_weights(include_buffers=False), checker.without_optional_gpu_extensions():
        model = load_object(cls, dict(kwargs))
    parameters = sum(p.numel() for p in model.parameters())
    need(parameters == spec["reference_base_parameters_meta"] and all(p.is_meta for p in model.parameters())
         and (model.motion_input_dim, model.output_dim, len(model.double_blocks), len(model.single_blocks))
         == (201, 201, 9, 18), "ORIGINAL_NATIVE_TRANSFORMER_IDENTITY")
    expected = model.state_dict()
    report.update(expected_state_keys=len(expected), expected_parameter_count=parameters, phase="RESTRICTED_PUBLISHER_LOAD")
    path = WEIGHTS / "latest.ckpt"
    def identity(p):
        s = p.lstat()
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns
    before = identity(path)
    need(path.is_file() and not path.is_symlink() and before[2] == 4171703514 and
         os.statvfs(path).f_flag & os.ST_RDONLY and zipfile.is_zipfile(path), "EXACT_READONLY_PUBLISHER_ZIP")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint["model_state_dict"]
    need(isinstance(state, dict) and all(isinstance(k, str) for k in state), "PUBLISHER_MODEL_STATE_DICT_REQUIRED")
    native = {k[len(PREFIX):]: value for k, value in state.items() if k.startswith(PREFIX)}
    extras = {k: value for k, value in state.items() if not k.startswith(PREFIX)}
    report.update(checkpoint_native_state_keys=len(native), pipeline_extra_keys=len(extras),
                  native_missing=len(set(expected) - set(native)), native_unexpected=len(set(native) - set(expected)),
                  missing_conditioning_keys=sorted(set(CONDITIONING) - set(extras)))
    need(set(expected) == set(native), "NATIVE_STATE_KEYS_DIFFER")
    need(all(isinstance(v, torch.Tensor) and v.device.type == "cpu" and v.shape == expected[k].shape
             and v.layout == torch.strided and not v.is_sparse for k, v in native.items()), "NATIVE_STATE_SHAPE_DIFFERS")
    report["phase"] = "STRICT_NATIVE_CPU_ASSIGN"
    result = model.load_state_dict(native, strict=True, assign=True)
    need(not result.missing_keys and not result.unexpected_keys and
         all(p.device.type == "cpu" for p in model.parameters()), "STRICT_CPU_ASSIGN_FAILED")
    loaded = model.state_dict()
    descriptors = []
    for key, val in sorted(loaded.items()):
        need(val.numel() > 0 and val.data_ptr() == native[key].data_ptr() and val.dtype == native[key].dtype,
             "LOADED_TENSOR_DOES_NOT_SHARE_CHECKPOINT_STORAGE")
        first = val[(0,) * val.ndim]
        last = val[tuple(length - 1 for length in val.shape)]
        need(torch.isfinite(first).item() and torch.isfinite(last).item(), "NONFINITE_NATIVE_BOUNDARY_VALUE")
        descriptors.append((key, list(val.shape), str(val.dtype)))
    for key, width in CONDITIONING.items():
        value = extras.get(key)
        need(isinstance(value, torch.Tensor) and value.device.type == "cpu" and tuple(value.shape) == (1, 1, width)
             and value.is_floating_point() and torch.isfinite(value).all().item(), "PIPELINE_CONDITIONING_DIFFERS")
    need(identity(path) == before and not torch.cuda.is_initialized(), "SOURCE_CHANGED_OR_DEVICE_CONTEXT_CREATED")
    for name, module in sys.modules.items():
        if name.startswith("hymotion.") and getattr(module, "__file__", None):
            path = Path(module.__file__).resolve()
            rel = path.relative_to(upstream).as_posix()
            need(verified.get(rel) == digest(path.read_bytes()), "UNPINNED_IMPORTED_HYMOTION_CODE")
    report.update(passed=True, phase="COMPLETE", actual_native_loaded_keys=len(loaded),
                  finite_boundary_tensors=len(loaded), conditioning_tensors_verified=len(CONDITIONING),
                  dtype_counts=dict(Counter(str(v.dtype) for v in loaded.values())),
                  native_schema_SHA256=digest(json.dumps(descriptors, separators=(",", ":")).encode()),
                  runtime_torch=str(torch.__version__), runtime_HIP=torch.version.hip)


if __name__ == "__main__":
    request = sys.argv[1]
    need(re.fullmatch("[a-f0-9]{32}", request), "EXACT_REQUEST")
    begin = time.monotonic()
    row = dict(request=request, step=assigned_step(), phase="START", passed=False, GPU=0,
               native_forwards=0, optimizer_updates=0, training_ready=False)
    try:
        with redirect_stdout(sys.stderr):
            verify_and_load(row)
    except (OSError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        category = str(exc)
        row["failure"] = category if re.fullmatch("[A-Z0-9_]+", category) else type(exc).__name__
    row.update(seconds=time.monotonic() - begin, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    print(json.dumps(row, sort_keys=True, allow_nan=False), flush=True)
    sys.exit(0 if row["passed"] else 2)
