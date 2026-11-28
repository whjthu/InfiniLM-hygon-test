"""Compare the deployed PEFT matcher over an unchanged, pre-injection module universe."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import inspect
import re

SAVED_TARGET = "b6d46f83ae54f75b59c8271444d893d949958ea4b945fc578c2f22f221fb66d9"
UTILS = (103252, "d14719d5813e5409411f924a52d34f973d192ca000107bf4cccd5feae6417a1e")
MODEL = (49179, "630140471a623e42f13061e61215b60ea45ca511ee729ab5e3a19337281780fb")
NATIVE_5620_TARGET = "a9112ab241271ff8b26ed5f406c421aaa4676274f7c42423d56e7cba14b4c6d6"
RESULT_5620 = "f3ff8ddb664352a21705c6a5351123b354b43a79d8b0d04f5a973dad14873347"
ACTIVATION_5620 = "66d2d126c8d2a05bb914308a7753e5925e9d1fc34bf512e45ea9e3b48a8eaf74"


def describe(left, right, pin):
    data = sorted(left)
    return {"count": len(data), "SHA256": pin(data), "same_as_other": left == right}


def universe(model, need):
    names = tuple(name for name, _ in model.named_modules())
    need(1 < len(names) <= 10000 and names[0] == "" and len(names) == len(set(names))
         and all(type(name) is str and len(name) <= 512 for name in names),
         "BOUNDED_COMPLETE_PREINJECTION_NAMED_MODULES")
    return names


def differences(saved, native):
    saved = saved.encode("utf-8")
    native = native.encode("utf-8")
    indexes = [i for i, (a, b) in enumerate(zip(saved, native)) if a != b]
    return {"same_byte_multiset": Counter(saved) == Counter(native),
            "differing_aligned_byte_count": len(indexes) + abs(len(saved) - len(native)),
            "first_differing_aligned_byte_index": indexes[0] if indexes else None}


def native_matcher(model, order, need):
    import peft
    from peft.tuners.lora.model import LoraModel
    from peft.tuners import tuners_utils

    root = Path(peft.__file__).parent / "tuners"
    utils_path, model_path = root / "tuners_utils.py", root / "lora/model.py"
    order.read(utils_path, UTILS[1], 512 << 10, exact=UTILS[0])
    order.read(model_path, MODEL[1], 512 << 10, exact=MODEL[0])
    need(type(model.base_model) is LoraModel and Path(inspect.getsourcefile(LoraModel)) == model_path,
         "EXACT_ACTUAL_PEFT_LORA_TUNER")
    matcher = model.base_model._check_target_module_exists
    fn = getattr(matcher, "__func__", matcher)
    base_fn = tuners_utils.BaseTuner._check_target_module_exists
    base_fn = getattr(base_fn, "__func__", base_fn)
    resolve = tuners_utils.check_target_module_exists
    need(fn is base_fn and Path(inspect.getsourcefile(fn)) == utils_path
         and fn.__globals__.get("check_target_module_exists") is resolve
         and Path(inspect.getsourcefile(resolve)) == utils_path
         and fn.__code__.co_firstlineno in (427, 428)
         and resolve.__code__.co_firstlineno == 1804,
         "EXACT_ACTIVE_PEFT_LORA_MATCHER_CALL_CHAIN")
    return matcher, tuners_utils._ExcludedModule, {
        "lora_tuner": {"bytes": MODEL[0], "SHA256": MODEL[1]},
        "resolver_file": {"bytes": UTILS[0], "SHA256": UTILS[1]},
        "wrapper_first_code_line": fn.__code__.co_firstlineno,
        "resolver_first_code_line": resolve.__code__.co_firstlineno,
    }

def matches(names, matcher, excluded_type, config, need):
    included, excluded = set(), set()
    for name in names:
        result = matcher(config, name)
        if isinstance(result, excluded_type):
            excluded.add(name)
        elif result is True or isinstance(result, re.Match):
            included.add(name)
        else:
            need(result is None or result is False, "UNRECOGNIZED_PEFT_MATCH_RESULT")
    return included, excluded


def compare(names, matcher, excluded_type, saved, native, injected, saved_shapes, current_shapes, pin, need):
    saved_hit, saved_excluded = matches(names, matcher, excluded_type, saved, need)
    native_hit, native_excluded = matches(names, matcher, excluded_type, native, need)
    got = list(injected)
    need(len(got) <= len(names) and all(type(name) is str and name in names for name in got),
         "BOUNDED_ACTUAL_PEFT_TARGETED_MODULE_NAMES")
    return {
        "preinjection_named_modules": {"count": len(names), "SHA256": pin(sorted(names))},
        "saved_targets": describe(saved_hit, native_hit, pin),
        "native_targets": describe(native_hit, saved_hit, pin),
        "saved_only_count": len(saved_hit - native_hit),
        "native_only_count": len(native_hit - saved_hit),
        "saved_excluded": describe(saved_excluded, native_excluded, pin),
        "native_excluded": describe(native_excluded, saved_excluded, pin),
        "injected_targets": describe(set(got), native_hit, pin),
        "injected_targets_no_duplicates": len(got) == len(set(got)),
        "saved_adapter": {"count": len(saved_shapes), "canonical_names_shapes_SHA256": pin(sorted(saved_shapes.items()))},
        "native_adapter": {"count": len(current_shapes), "canonical_names_shapes_SHA256": pin(sorted(current_shapes.items()))},
        "saved_native_canonical_adapter_exact_equal": saved_shapes == current_shapes,
        "regex_byte_difference": differences(saved.target_modules, native.target_modules),
    }


def accept(report, need):
    need(report["saved_targets"]["count"] > 0 and report["saved_targets"]["same_as_other"]
         and report["saved_excluded"]["same_as_other"], "EXACT_PEFT_TARGET_AND_EXCLUSION_SET_OVER_ALL_MODULES")
    need(report["injected_targets_no_duplicates"] and report["injected_targets"]["same_as_other"],
         "EXACT_ACTUAL_PEFT_INJECTED_TARGETS")
    need(report["saved_native_canonical_adapter_exact_equal"], "EXACT_ALL_CP2_ADAPTER_NAMES_AND_SHAPES")
