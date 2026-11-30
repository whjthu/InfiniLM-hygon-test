"""Verify the actual loaded Gemma TrainingArguments and CPU parser without loading data."""
import argparse
import ast
from contextlib import redirect_stderr, redirect_stdout
import dataclasses
from hashlib import sha256
import importlib
import inspect
import json
import os
from pathlib import Path
import re
import socket
import stat
import sys


SOURCE_PIN = "655b34b9343e7904b62e248d41ce823c28ed7b49b8641272688072edc8081228"
ARCHIVE_PIN = "8383e23793cb5c22e7fe2b1b16c632cd9610995aee7f9ebbd9923eae30694839"
MOUNTED = Path("/minicpm-transformers/transformers/training_args.py")
ORIGINAL_V3_PIN = {"bytes": 140158, "SHA256": "67e63d9b8a68a1547c0f3d17eac51034592da669d01cf03b4471b0b77f22a756"}
CANDIDATE = {"bytes": 141713, "SHA256": "9f8efa157954d691d260f97ddd50dd2a88c7a19db7f3457283c93492f7547035"}
PARENT = "1103606"
NODE = "f13r1n15"
BLOCK = ("f19cdb27afb645d8896a6c8fc4fc4a3e", "c026ddc8ce914d8c960ce636bdd037d6", "e99e2a9b128f4e3789f7d2eb8562fae7")


def need(ok, code):
    if not ok:
        raise ValueError(code)


def observe_file(path):
    before = path.lstat()
    need(path.resolve(strict=True) == path and stat.S_ISREG(before.st_mode) and 0 < before.st_size <= 512 << 10,
         "EXACT_CANONICAL_BOUNDED_TRAINING_ARGS_PROVIDER")
    state = lambda f: (f.st_dev, f.st_ino, f.st_size, f.st_mtime_ns, f.st_ctime_ns)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), "rb") as stream:
        opened = os.fstat(stream.fileno())
        raw = stream.read((512 << 10) + 1)
        closed = os.fstat(stream.fileno())
        readonly = bool(os.fstatvfs(stream.fileno()).f_flag & os.ST_RDONLY)
    need(state(before) == state(opened) == state(closed) == state(path.lstat()) and len(raw) == before.st_size,
         "EXACT_STABLE_LOADED_PROVIDER_SOURCE")
    return raw, {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}, readonly


def structural_use_cpu(raw):
    classes = [node for node in ast.parse(raw).body if isinstance(node, ast.ClassDef) and node.name == "TrainingArguments"]
    need(len(classes) == 1, "EXACT_TRAINING_ARGUMENTS_CLASS_SOURCE")
    fields = [node for node in classes[0].body if isinstance(node, ast.AnnAssign)
              and isinstance(node.target, ast.Name) and node.target.id == "use_cpu"]
    need(len(fields) == 1, "EXACT_ONE_TRAINING_ARGUMENTS_USE_CPU_FIELD")
    return fields[0].lineno


def runtime_type(training, cls):
    lineage = type(training).__mro__
    need(cls in lineage and cls.__module__ == "transformers.training_args" and
         cls.__qualname__ == "TrainingArguments" and dataclasses.is_dataclass(cls) and
         "use_cpu" in {field.name for field in dataclasses.fields(cls)},
         "EXACT_RUNTIME_TRAINING_ARGUMENTS_DATACLASS_ALIAS")
    need(training.use_cpu is training.bf16 is True, "EXACT_REAL_PARSED_CPU_BF16_ARGUMENTS")
    return [f"{base.__module__}.{base.__qualname__}" for base in lineage]


def provider_and_parse(probe, scratch, report):
    from probe import native_route as route
    torch, shard_class = probe.provider()
    torch.load = torch.serialization.load = probe.deny
    import safetensors
    import safetensors.torch
    safetensors.safe_open = safetensors.torch.safe_open = safetensors.torch.load_file = probe.deny

    report["phase"] = "actual_swift_sft_and_loaded_training_arguments"
    swift_sources = {rel: probe.runtime.pin(route.SWIFT / rel, size, checksum)
                     for rel, (size, checksum) in route.SOURCES.items()}
    sft = importlib.import_module("swift.pipelines.train.sft")
    training = importlib.import_module("transformers.training_args")
    package = importlib.import_module("transformers")
    loaded = Path(training.__file__).resolve(strict=True)
    raw, facts, readonly = observe_file(loaded)
    cls = training.TrainingArguments
    report["loaded"] = {**facts, "basename": loaded.name, "read_only": readonly, "is_exact_mounted_path": loaded == MOUNTED,
                        "path_SHA256": sha256(os.fsencode(loaded)).hexdigest(),
                        "matches_original_wrong_pin": facts == ORIGINAL_V3_PIN,
                        "matches_mounted_candidate": facts == CANDIDATE,
                        "module_spec_file_identity": Path(training.__spec__.origin).resolve(strict=True) == loaded,
                        "top_level_export_same": package.TrainingArguments is cls,
                        "class_source_file_same": Path(inspect.getsourcefile(cls)).resolve(strict=True) == loaded}
    need(loaded == MOUNTED and facts == CANDIDATE and readonly and all(report["loaded"][key] for key in
         ("module_spec_file_identity", "top_level_export_same", "class_source_file_same")),
         "EXACT_ACTUALLY_LOADED_MOUNTED_TRAINING_ARGS")
    report["loaded"]["use_cpu_source_line"] = structural_use_cpu(raw)
    need(Path(sft.__file__) == route.SWIFT / "pipelines/train/sft.py" and
         inspect.getsourcefile(sft.SwiftSft._get_dataset) == str(route.SWIFT / "pipelines/train/sft.py"),
         "EXACT_DEPLOYED_SWIFT_SFT_PROVIDER")
    report["phase"] = "actual_swift_parser"
    # Capture the single live parser result while reusing all V3 parsed options.
    command = json.loads(probe.runtime.pin(probe.HERE / "continuous-plan.json", 32768, probe.PLAN_PIN, exact=False))["command"]
    parsed, _unused_loader = route.original_loader(command, probe.VIEW, probe.PROCESSOR, scratch / "unused",
                                                   sft.SwiftSft, sft.SwiftSft._get_dataset)
    report["training_args_MRO"] = runtime_type(parsed.training_args, cls)
    need(parsed.model_type == parsed.template == "gemma3_vision" and parsed.max_length == 512 and parsed.max_pixels == 262144,
         "EXACT_PARSED_ORIGINAL_GEMMA_TEMPLATE")
    mixin = importlib.import_module("swift.trainers.mixin").DataLoaderMixin
    impl = importlib.import_module("swift.dataloader.shard")
    need(route.method_globals_are_actual(mixin.get_train_dataloader, impl) and shard_class is impl.BatchSamplerShard and
         not torch.cuda.is_initialized(), "EXACT_NATIVE_SAMPLER_LOADER_PROVIDER_NO_DEVICE")
    report["parsed"] = {key: getattr(parsed, key) for key in ("seed", "data_seed", "dataset_shuffle",
        "train_dataloader_shuffle", "dataloader_num_workers", "dataloader_drop_last", "per_device_train_batch_size",
        "gradient_accumulation_steps", "max_steps", "split_dataset_ratio", "group_by_length", "packing", "padding_free")}
    report["parsed"].update(use_cpu=parsed.training_args.use_cpu, bf16=parsed.training_args.bf16)
    report["sampler"] = {"source_SHA256": probe.runtime.SHARD_PIN, "provider_same_object": True,
                         "loader_lexical_SHA256": probe.runtime.METHOD_LEXICAL_PIN, "arrow_iterator_called": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--request", required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    step = os.environ.get("SLURM_STEP_ID", "")
    need(sys.platform == "linux" and re.fullmatch("[a-f0-9]{32}", args.request) and args.request not in BLOCK and
         step.isdecimal() and step != "6042" and PARENT == os.environ.get("SLURM_JOB_ID") and
         socket.gethostname().split(".")[0] == NODE and not os.environ.get("SLURM_STEP_GPUS") and
         os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0") and
         any({"job_" + PARENT, "step_" + step} <= set(row.split(":")[-1].split("/"))
             for row in Path("/proc/self/cgroup").read_text().splitlines()),
         "EXACT_NEW_NUMBERED_N15_ZERO_GRES_CONTEXT")
    need(all(os.environ.get(key) == "-1" for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
         and all(os.environ.get(key) == "1" for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE")),
         "EXACT_MASKED_OFFLINE_PROVIDERS")
    need(args.source.is_absolute() and args.source.resolve(strict=True) == args.source and
         bool(args.source.stat().st_mode & stat.S_IFDIR) and bool(os.statvfs(args.source).f_flag & os.ST_RDONLY),
         "EXACT_RO_FROZEN_V3_ROOT")
    sys.path.insert(0, str(args.source))
    import probe

    probe.source_manifest(SOURCE_PIN)
    scratch = probe.scratch_root(args.scratch)
    need(not any(scratch.iterdir()), "EXACT_EMPTY_PRIVATE_CPU_SCRATCH")
    for name in ("TMPDIR", "HF_HOME", "MODELSCOPE_CACHE", "HF_DATASETS_CACHE"):
        folder = scratch / name.lower()
        folder.mkdir(mode=0o700)
        os.environ[name] = str(folder)
    def audit(event, values):
        probe.audit(event, values)
        if event == "open" and values and isinstance(values[0], (str, bytes)) and os.fsdecode(values[0]) == str(probe.VIEW):
            probe.deny()
    sys.addaudithook(audit)
    report = dict(request=args.request, step=PARENT + "." + step, previous_failed_step="1103606.6042", archive_SHA256=ARCHIVE_PIN,
                  passed=False, phase="start", original_training_view_opened=False, arrow_loads=0, optimizer_updates=0,
                  GPU=0, model_loads=0, planned_original_occurrences=800, planned_original_rank_slots=96)
    try:
        with open(os.devnull, "w", encoding="utf-8") as sink, redirect_stdout(sink), redirect_stderr(sink):
            provider_and_parse(probe, scratch, report)
        report.update(passed=True, phase="complete")
    except (OSError, ImportError, AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        report["failure"] = probe.runtime.failure(exc)
    print(json.dumps(report, sort_keys=True, separators=(",", ":")), flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
