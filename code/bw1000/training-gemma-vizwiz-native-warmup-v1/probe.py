"""Check the exact live ratio migration and three native scheduler-only LR positions."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import sys
import warnings

import lineage
import native_route
from warmup import NOMINAL_STEPS, TRAINER_PATH, TRAINER_SHA, bound_source, migrated_ratio, warmup_need as need


HERE = Path(__file__).resolve().parent
R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
VIEW = R / "incoming/gemma-vizwiz-train-only-800-v1/train800-swift.jsonl"
PROCESSOR = R / "results/training-gemma-processor-assets-v1/models/gemma-3-4b-it"
NO_REPLAY = ("c96ef5de64904da7a94590da15e57ff6", "5d5c303b7a2444efa73af95ccc607e0a")
PLAN = "12d67618d386b04ac973e59e4580f32e8cb938e77d7322fb2bd5e4c31bf64de7"
PROCESSOR_MF = "eaab7b89d89e5cbe27391c3601ab36acfa5aa35f8c0ea18f6f1730d5424d228b"
VIEW_SHA = "cebeecad13db010a06f2ae7ef48260c6b26cc5ad42ea4993f6b8a60849ce1ad4"
EXPECTED_LR = (0.0, 0.0001, 9.957224306869053e-05)
MASKS = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
SWIFT_MIXIN_PIN = (64818, "6b6de2e7503ce414cb837961e1355be41a56787ecca502e8570bfcfa36c15ab9")
CALLBACK_FILES = {
    "optimizers/__init__.py": (135, "22cf8ce484b126cf305bdcf4f584c778b12189535c607550e1bed1b757f3fa10"),
    "optimizers/mapping.py": (580, "0c3a0dad825a7f62b48822582fb19bb7b72315471d0964278165eac828a763f4"),
    "optimizers/base.py": (2212, "ecaba5a3e1cf8c3bc18bcfbe5856d319e4d228fa77cead7570189bb71b51b25b"),
}
OPTIMIZATION_PIN = (55023, "985f8bef608fa57dd2c01e93869424ad193ffe82f03390f22cfd3d3ca99dad27")
FILES = {"warmup.py", "probe.py", "native_route.py", "lineage.py", "continuous-plan.json", "MODEL_PROCESSOR_FILES.json"}


def pin(path, size, digest, exact=True):
    before = path.lstat()
    need(path.resolve(strict=True) == path and stat.S_ISREG(before.st_mode) and 0 < before.st_size <= size and
         (not exact or before.st_size == size), "EXACT_CANONICAL_BOUNDED_PIN")
    ids = lambda info: (info.st_ino, info.st_dev, info.st_size, info.st_ctime_ns, info.st_mtime_ns)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), "rb") as stream:
        need(bool(os.fstatvfs(stream.fileno()).f_flag & os.ST_RDONLY), "EXACT_NATIVE_PROBE_READONLY_INPUT")
        opened = os.fstat(stream.fileno())
        raw = stream.read(size + 1)
        after = os.fstat(stream.fileno())
    need(ids(before) == ids(opened) == ids(after) == ids(path.lstat()) and len(raw) == before.st_size and
         sha256(raw).hexdigest() == digest, "EXACT_STABLE_PROBE_INPUT_SHA")
    return raw


def deny(*_, **__):
    raise PermissionError("NO_MODEL_OR_GPU_OR_MEDIA")


def audit(event, values):
    if event == "open" and values and isinstance(values[0], (str, bytes)):
        path = os.fsdecode(values[0])
        if re.search(r"\.(safetensors|pt|pth|bin|jpe?g|png|webp)(?:$|/)", path, flags=re.I) or re.match(
                r"^/dev/(?:kfd|dri)(?:$|/)", path):
            deny()
    if event == "socket.connect" and len(values) == 2 and getattr(values[0], "family", None) in (
            socket.AF_INET, socket.AF_INET6):
        deny()


def native_scheduler(Seq2SeqTrainer, Trainer, val, optimizer):
    from swift.optimizers import OptimizerCallback, optimizers_map
    from swift.optimizers import base, mapping
    from swift.trainers.mixin import SwiftMixin
    from transformers import optimization

    need(Seq2SeqTrainer.create_scheduler is SwiftMixin.create_scheduler, "EXACT_SWIFT_TRAINER_SCHEDULER_PROVIDER")
    swift = native_route.SWIFT
    extent, sha = SWIFT_MIXIN_PIN
    bound_source(SwiftMixin.create_scheduler, swift / "trainers/mixin.py", sha, extent, extent)
    bound_source(Trainer.create_scheduler, TRAINER_PATH, TRAINER_SHA, 512 << 10)
    for relative, stamp in CALLBACK_FILES.items():
        pin(swift / relative, *stamp)
    base_extent, base_sha = CALLBACK_FILES["optimizers/base.py"]
    bound_source(OptimizerCallback.create_scheduler, swift / "optimizers/base.py", base_sha, base_extent, base_extent)
    optimizer_extent, optimizer_sha = OPTIMIZATION_PIN
    for fn in (optimization.get_scheduler, optimization.get_cosine_schedule_with_warmup):
        bound_source(fn, TRAINER_PATH.with_name("optimization.py"), optimizer_sha, optimizer_extent, optimizer_extent)
    need(OptimizerCallback is base.OptimizerCallback and optimizers_map is mapping.optimizers_map and
         optimizers_map["default"] is OptimizerCallback and val.optimizer is None and val.optim_args is None and
         getattr(val.optim, "value", val.optim) == "adamw_torch" and sys.getprofile() is None,
         "EXACT_SWIFT_DEFAULT_NATIVE_OPTIMIZER_CALLBACK_ROUTE")
    trainer = object.__new__(Seq2SeqTrainer)
    trainer.args = val
    trainer.optimizer = optimizer
    trainer.lr_scheduler = None
    trainer.optimizer_callback = optimizers_map[val.optimizer or "default"](val, trainer)
    need(type(trainer.optimizer_callback) is OptimizerCallback, "EXACT_NATIVE_SWIFT_DEFAULT_CALLBACK_INSTANCE")
    expected = {
        SwiftMixin.create_scheduler.__code__: "SwiftMixin",
        OptimizerCallback.create_scheduler.__code__: "OptimizerCallback",
        Trainer.create_scheduler.__code__: "HFTrainer",
        optimization.get_scheduler.__code__: "HFGetScheduler",
        optimization.get_cosine_schedule_with_warmup.__code__: "HFCosineScheduler",
    }
    seen = []
    def observe(frame, event, _):
        if event == "call" and frame.f_code in expected:
            seen.append(expected[frame.f_code])
    try:
        sys.setprofile(observe)
        lr = trainer.create_scheduler(NOMINAL_STEPS, optimizer=optimizer)
    finally:
        sys.setprofile(None)
    need(seen == list(expected.values()), "EXACT_EXECUTED_SWIFT_HF_COSINE_CHAIN")
    return lr, seen


def schedule(scheduler, optimizer, param, torch):
    previous = param.detach().clone()
    actual = []
    notices = 0
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        for position in range(3):
            need(scheduler.last_epoch == position and len(optimizer.param_groups) == 1 and not optimizer.state,
                 "EXACT_SCHEDULER_POSITION_AND_EMPTY_ADAMW")
            lr = optimizer.param_groups[0]["lr"]
            need(type(lr) is float and math.isfinite(lr) and scheduler.get_last_lr() == [lr],
                 "EXACT_NATIVE_LR_OBSERVATION")
            actual.append(lr)
            if position < 2:
                scheduler.step()
        notices = len(captured)
    need(tuple(actual) == EXPECTED_LR and torch.equal(param.detach(), previous) and not optimizer.state,
         "EXACT_ORIGINAL_LR0_THEN_TWO_POSITIVE_POSITIONS_WITHOUT_ADAMW_UPDATE")
    return {"LR_before_update_positions_1_2_3": actual, "scheduler_only_advances": 2,
            "scheduler_warnings": notices, "optimizer_step_calls": 0, "dummy_parameter_changed": False}


def run(args):
    need(all(os.environ.get(name) == "-1" for name in MASKS) and
         all(os.environ.get(name) == "1" for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE")),
         "EXACT_MASKED_NATIVE_OFFLINE_CPU_ENVIRONMENT")
    step_id = os.environ.get("SLURM_STEP_ID", "")
    need(os.environ.get("SLURM_JOB_ID") == "1103606" and step_id.isdecimal() and
         socket.gethostname().split(".")[0] == "f13r1n12" and
         not os.environ.get("SLURM_STEP_GPUS") and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0") and
         any("/job_1103606/step_" + step_id + "/" in line + "/"
             for line in Path("/proc/self/cgroup").read_text().splitlines()), "EXACT_N12_NUMBERED_ZERO_GRES_ROLE")
    need(re.fullmatch("[a-f0-9]{32}", args.request) and args.request not in NO_REPLAY and
         args.request in args.output.name and args.output.parent.resolve(strict=True) == args.output.parent and
         args.output.is_relative_to(R / "results"), "EXACT_FRESH_CPU_WARMUP_RESULT_ROOT")
    scratch = args.scratch
    info = scratch.lstat()
    need(scratch.is_relative_to(Path("/tmp")) and scratch.resolve(strict=True) == scratch and stat.S_ISDIR(info.st_mode)
         and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700 and not any(scratch.iterdir()),
         "EXACT_NEW_PRIVATE_LOCAL_CPU_SCRATCH")
    os.umask(0o077)
    os.environ.update(HOME=str(scratch), HF_HOME=str(scratch / "hf"), XDG_CACHE_HOME=str(scratch / "xdg"),
                      MODELSCOPE_CACHE=str(scratch / "ms"), TMPDIR=str(scratch))
    source = lineage.strict_json(pin(HERE / "SOURCE_FILES.json", 8192, args.manifest_sha, exact=False))["files"]
    need(set(source) == FILES, "EXACT_BOUND_WARMUP_MEMBERS")
    for name, stamp in source.items():
        pin(HERE / name, stamp["bytes"], stamp["SHA256"])
    plan = lineage.strict_json(pin(HERE / "continuous-plan.json", 5398, PLAN))
    pin(VIEW, 345722, VIEW_SHA)
    processor = lineage.strict_json(pin(HERE / "MODEL_PROCESSOR_FILES.json", 2107, PROCESSOR_MF))["files"]
    need(len(processor) == 14 and set(processor) == {path.name for path in PROCESSOR.iterdir()},
         "EXACT_TRAIN_PROCESSOR_METADATA_FILES")
    for name, stamp in processor.items():
        pin(PROCESSOR / name, stamp["bytes"], stamp["SHA256"])
    sys.addaudithook(audit)

    import torch
    import transformers
    from swift.trainers import Seq2SeqTrainer
    from transformers.trainer import Trainer

    need(metadata.version("transformers") == "5.12.1" and metadata.version("ms-swift") == "4.4.2"
         and metadata.version("torch") == "2.10.0+das.opt1.dtk2604.2606161421.g91a580"
         and torch.__version__ == "2.10.0" and torch.version.hip == "6.3.26113" and torch.version.cuda is None
         and not torch.cuda.is_initialized(), "EXACT_ACTUAL_VIZWIZ_CPU_PROVIDER")
    torch.cuda._lazy_init = deny
    torch.load = torch.serialization.load = deny
    cls, get_data = native_route.actual_swift(pin)
    parsed, _ = native_route.original_loader(plan["command"], VIEW, PROCESSOR, scratch / "unused", cls, get_data)
    argv = native_route.rewrite_args(plan["command"], VIEW, PROCESSOR, scratch / "unused")
    details = migrated_ratio(parsed.training_args, argv, transformers.TrainingArguments)
    val = parsed.training_args
    need(str(val.lr_scheduler_type.value) == "cosine" and val.learning_rate == 1e-4 and
         val.adam_beta1 == .9 and val.adam_beta2 == .95 and val.adam_epsilon == 1e-8 and val.weight_decay == .1,
         "EXACT_PARSED_ORIGINAL_GEMMA_ADAMW_COSINE")
    dummy = torch.nn.Parameter(torch.tensor([1.0], device="cpu"))
    opt = torch.optim.AdamW([dummy], lr=val.learning_rate, betas=(val.adam_beta1, val.adam_beta2),
                            eps=val.adam_epsilon, weight_decay=val.weight_decay)
    lr_scheduler, chain = native_scheduler(Seq2SeqTrainer, Trainer, val, opt)
    need(type(lr_scheduler) is torch.optim.lr_scheduler.LambdaLR, "EXACT_NATIVE_COSINE_LAMBDALR")
    rates = schedule(lr_scheduler, opt, dummy, torch)
    need(not torch.cuda.is_initialized(), "EXACT_ZERO_CUDA_INITIALIZATION")
    return dict(request=args.request, step="1103606." + step_id, passed=True, warmup=details, scheduler=rates,
                scheduler_source_SHA256=TRAINER_SHA, native_scheduler_call_chain=chain, source_manifest_SHA256=args.manifest_sha,
                actual_model_loads=0, actual_optimizer_updates=0, GPU_GO=False, training_ready=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--manifest-sha", required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = run(args)
    raw = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
    args.output.mkdir(mode=0o700)
    with (args.output / "result.json").open("xb") as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    print(json.dumps(dict(passed=True, request=args.request, result_SHA256=sha256(raw).hexdigest()), sort_keys=True))


if __name__ == "__main__":
    main()
