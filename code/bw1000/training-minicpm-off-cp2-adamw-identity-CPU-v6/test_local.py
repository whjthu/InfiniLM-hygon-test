import functools
import hashlib
import json
import re
from types import SimpleNamespace
import unittest

import bundle
import target_semantics as witness


class Excluded:
    pass


def fixture_match(config, key):
    if key in config.excludes:
        return Excluded()
    return re.fullmatch(config.target_modules, key)


def pin(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def need(ok, code):
    if not ok:
        raise ValueError(code)


class Tests(unittest.TestCase):
    def compare(self, native, *, injected=("text.a", "text.b"), current=None, exclusions=()):
        saved = SimpleNamespace(target_modules=r"text\.(a|b)", excludes=())
        native = SimpleNamespace(target_modules=native, excludes=exclusions)
        shapes = {"internal.a.lora_A.weight": (16, 32), "internal.b.lora_B.weight": (32, 16)}
        signature = functools.partial(witness.compare, ("", "text", "text.a", "text.b", "vision", "vision.b"),
                                      fixture_match, Excluded, saved, native, injected, shapes)
        return signature(current if current is not None else shapes, pin, need)

    def test_real_set_comparison(self):
        report = self.compare(r"text\.(b|a)")
        witness.accept(report, need)
        self.assertTrue(report["regex_byte_difference"]["same_byte_multiset"])
        self.assertEqual(report["saved_targets"]["count"], 2)
        self.assertEqual(report["preinjection_named_modules"]["count"], 6)
        self.assertNotIn("text.a", json.dumps(report))

    def test_reject_same_count_wrong_universe_members_or_exclusion(self):
        drift = self.compare(r"(text\.a|vision\.b)", injected=("text.a", "vision.b"))
        self.assertEqual(drift["native_targets"]["count"], drift["saved_targets"]["count"])
        self.assertEqual((drift["saved_only_count"], drift["native_only_count"]), (1, 1))
        with self.assertRaisesRegex(ValueError, "EXACT_PEFT_TARGET_AND_EXCLUSION_SET_OVER_ALL_MODULES"):
            witness.accept(drift, need)
        with self.assertRaisesRegex(ValueError, "EXACT_PEFT_TARGET_AND_EXCLUSION_SET_OVER_ALL_MODULES"):
            witness.accept(self.compare(r"text\.(b|a)", exclusions=("vision.b",)), need)

    def test_injection_and_canonical_shapes_required(self):
        with self.assertRaisesRegex(ValueError, "EXACT_ACTUAL_PEFT_INJECTED_TARGETS"):
            witness.accept(self.compare(r"text\.(b|a)", injected=("text.a",)), need)
        with self.assertRaisesRegex(ValueError, "EXACT_ALL_CP2_ADAPTER_NAMES_AND_SHAPES"):
            witness.accept(self.compare(r"text\.(b|a)", current={"changed": (16, 32)}), need)

    def test_cpu_optimizer_callers_and_implementation_unchanged(self):
        old, _ = bundle.frozen()
        new = bundle.sources()
        self.assertEqual(set(new) - set(old), {"target_semantics.py"})
        stop = b"def main("
        start = b"def cpu_optimizer("
        self.assertEqual(old["probe.py"].split(start)[1].split(stop)[0], new["probe.py"].split(start)[1].split(stop)[0])


if __name__ == "__main__":
    unittest.main()
