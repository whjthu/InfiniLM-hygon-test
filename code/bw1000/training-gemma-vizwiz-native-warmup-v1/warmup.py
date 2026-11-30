"""Validate the original ratio using the authenticated native Transformers policy."""
from hashlib import sha256
import inspect
from pathlib import Path
import stat


ARGS_PATH = Path("/minicpm-transformers/transformers/training_args.py")
ARGS_SHA = "9f8efa157954d691d260f97ddd50dd2a88c7a19db7f3457283c93492f7547035"
ARGS_BYTES = 141713
WARMUP_RATIO = 0.03
NOMINAL_STEPS = 25
TRAINER_PATH = ARGS_PATH.with_name("trainer.py")
TRAINER_SHA = "c1a56423fcfcf9cfec6847467ffb2e2c8a9a9e8cc1836b82c87ed0c81e504be0"


def warmup_need(ok, code):
    if not ok:
        raise ValueError(code)


def original_ratio_argv(argv):
    def option(token):
        return token.split("=", 1)[0].replace("-", "_").lstrip("_")
    flags = [index for index, token in enumerate(argv) if token.startswith("--") and option(token) == "warmup_ratio"]
    warmup_need(len(flags) == 1 and argv[flags[0]:flags[0]+2] == ["--warmup_ratio", "0.03"] and
                not any(token.startswith("--") and option(token) == "warmup_steps" for token in argv),
                "EXACT_ORIGINAL_VIZWIZ_RATIO_CLI_NO_EXPLICIT_STEP_OVERRIDE")


def bound_source(fn, path, digest, limit, extent=None):
    body_path = Path(inspect.getsourcefile(fn))
    warmup_need(body_path == path and path.resolve(strict=True) == path, "EXACT_TRANSFORMERS_CALLABLE_ORIGIN")
    before = path.lstat()
    warmup_need(stat.S_ISREG(before.st_mode) and 0 < before.st_size <= limit and
                (extent is None or before.st_size == extent), "EXACT_TRANSFORMERS_CALLABLE_EXTENT")
    with path.open("rb") as stream:
        import os
        same = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        start = os.fstat(stream.fileno())
        raw = stream.read(limit + 1)
        stop = os.fstat(stream.fileno())
        warmup_need(same(before) == same(start) == same(stop) == same(path.lstat()) and
                    bool(os.fstatvfs(stream.fileno()).f_flag & os.ST_RDONLY) and len(raw) == before.st_size and
                    sha256(raw).hexdigest() == digest, "EXACT_READONLY_TRANSFORMERS_CALLABLE_BYTES")
    return sha256(raw).hexdigest()


def migrated_ratio(args, argv, training_args, verify=bound_source):
    original_ratio_argv(argv)
    method = args.get_warmup_steps
    expected = training_args.get_warmup_steps
    warmup_need(getattr(method, "__func__", None) is expected and getattr(method, "__self__", None) is args,
                "EXACT_LIVE_TRANSFORMERS_WARMUP_CALLABLE")
    verify(expected, ARGS_PATH, ARGS_SHA, ARGS_BYTES, ARGS_BYTES)
    warmup_need(type(args.max_steps) is int and args.max_steps == NOMINAL_STEPS and
                type(args.warmup_ratio) is float and args.warmup_ratio == WARMUP_RATIO and
                type(args.warmup_steps) is float and args.warmup_steps == WARMUP_RATIO,
                "EXACT_ORIGINAL_VIZWIZ_MIGRATED_FLOAT_RATIO")
    actual = method(NOMINAL_STEPS)
    warmup_need(type(actual) is int and actual == 1, "EXACT_NATIVE_WARMUP_STEPS_ONE")
    return {"warmup_ratio": args.warmup_ratio, "warmup_steps_representation": "migrated_ratio_float",
            "warmup_steps_stored": args.warmup_steps, "effective_warmup_steps": actual,
            "explicit_integer_override": False, "nominal_steps": NOMINAL_STEPS}
