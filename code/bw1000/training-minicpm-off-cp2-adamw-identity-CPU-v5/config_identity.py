"""Bind the actual constructor argument to Swift's deployed PEFT config class."""
import inspect
from importlib import import_module
from math import isfinite
from hashlib import sha256
from pathlib import Path

SWIFT_FILES = {
    "pipelines/train/tuner.py": (18778, "eaccb40ba11e132d647022d940ab6f396a36ac3227640be536fb0510a9e89fe8"),
    "tuners/__init__.py": (2880, "cbcdb4dbcb03651b2bd828a668e9abaf7c55ae3f10f8db9aff4bac6f083fc7b4"),
    "tuners/peft.py": (17707, "d6436ad1c76ab390bcd5992633d73fea5849887c49c42f50bdce1e2f0ec82598"),
}
PEFT_HELPER = "714db3bc17ac5d3d72baea44a29f836199da731cecc7e96f9cf367ebcd6089a1"


def resolve(order, tuner, helper, base, need):
    for relative, (size, digest) in SWIFT_FILES.items():
        order.read(order.SWIFT / relative, digest, 262144, exact=size)
    need(Path(inspect.getsourcefile(tuner)) == order.SWIFT / "pipelines/train/tuner.py",
         "EXACT_ACTIVE_SWIFT_TUNER")
    helper_path = Path(inspect.getsourcefile(helper))
    order.read(helper_path, PEFT_HELPER, 262144)
    from swift import tuners
    swift_peft = import_module("swift.tuners.peft")

    expected = tuners.LoraConfig
    need(Path(tuners.__file__) == order.SWIFT / "tuners/__init__.py"
         and Path(swift_peft.__file__) == order.SWIFT / "tuners/peft.py"
         and expected is swift_peft.LoraConfig
         and isinstance(expected, type) and expected is not base and base in expected.__mro__[1:],
         "EXACT_SWIFT_REEXPORTED_STRICT_PEFT_SUBTYPE")
    base_path = Path(inspect.getsourcefile(base))
    need(base_path.is_relative_to(helper_path.parent) and base_path.suffix == ".py",
         "EXACT_ACTIVE_PEFT_BASE_PROVIDER_LOCATION")
    with base_path.open('rb') as stream:
        digest = sha256(stream.read(262145)).hexdigest()
    base_raw = order.read(base_path, digest, 262144)
    return expected, {"swift": {k: {"bytes": sz, "SHA256": digest}
                                for k, (sz, digest) in SWIFT_FILES.items()},
                      "peft_helper_SHA256": PEFT_HELPER,
                      "observed_peft_base_SHA256": sha256(base_raw).hexdigest()}


def class_id(cls):
    return f"{cls.__module__}.{cls.__qualname__}"


def observe(actual, expected, base, saved, target_regex_identity):
    cls = type(actual)
    attrs = {name: getattr(actual, name, None) for name in
             ("r", "lora_alpha", "lora_dropout", "bias", "inference_mode")}
    modules = getattr(actual, "modules_to_save", None)
    task = getattr(actual, "task_type", None)
    targets = getattr(actual, "target_modules", None)
    try:
        target = target_regex_identity(targets)
    except ValueError:
        target = None
    expected_target = target_regex_identity(saved["target_modules"])
    return {
        "class": class_id(cls), "expected_class": class_id(expected),
        "mro": [class_id(member) for member in cls.__mro__],
        "exact_swift_class": cls is expected, "strict_peft_subtype": base in cls.__mro__[1:],
        "r": attrs["r"] if type(attrs["r"]) is int else None,
        "alpha": attrs["lora_alpha"] if type(attrs["lora_alpha"]) is int else None,
        "dropout": attrs["lora_dropout"] if type(attrs["lora_dropout"]) is float and isfinite(attrs["lora_dropout"]) else None,
        "bias_none": type(attrs["bias"]) is str and attrs["bias"] == saved["bias"] == "none",
        "inference_mode_false": attrs["inference_mode"] is False,
        "modules_to_save_count": (0 if modules is None else len(modules)
                                  if type(modules) in (list, tuple, set, frozenset) else None),
        "task_type_matches": isinstance(task, str) and task == saved["task_type"] == "CAUSAL_LM",
        "target_regex": target, "target_regex_matches_saved": target == expected_target,
    }


def accept(rows, need):
    need(len(rows) == 1, "EXACTLY_ONE_NATIVE_PEFT_CONFIG_CALL")
    row = rows[0]
    need(row["exact_swift_class"] and row["strict_peft_subtype"], "EXACT_NATIVE_SWIFT_PEFT_CONFIG_CLASS")
    need(row["r"] == 16 and row["alpha"] == 32 and row["dropout"] == .05
         and row["bias_none"] and row["inference_mode_false"] and row["modules_to_save_count"] == 0
         and row["task_type_matches"] and row["target_regex_matches_saved"],
         "EXACT_NATIVE_SWIFT_PEFT_CONFIG_SEMANTICS")
