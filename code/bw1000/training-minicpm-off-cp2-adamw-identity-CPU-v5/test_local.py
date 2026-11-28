import hashlib
import unittest
from types import SimpleNamespace

from bundle import frozen_sources, sources
from config_identity import accept, observe


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def target(value):
    if type(value) is not str:
        raise ValueError("fixture only accepts regex strings")
    return {"target_regex_SHA256": hashlib.sha256(value.encode()).hexdigest()}


class Base:
    pass


class Swift(Base):
    pass


class Untrusted(Swift):
    pass


class Tests(unittest.TestCase):
    saved = {"target_modules": "native[.].+", "task_type": "CAUSAL_LM", "bias": "none"}

    def row(self, cls=Swift, **overrides):
        fields = dict(target_modules=self.saved["target_modules"], task_type="CAUSAL_LM", bias="none",
                      r=16, lora_alpha=32, lora_dropout=.05, inference_mode=False, modules_to_save=None)
        actual = cls()
        actual.__dict__.update(fields | overrides)
        return observe(actual, Swift, Base, self.saved, target)

    def test_exact_class_and_subtype(self):
        expected = self.row()
        accept([expected], need)
        self.assertEqual(expected["mro"], ["__main__.Swift", "__main__.Base", "builtins.object"])
        for cls in (Base, Untrusted, SimpleNamespace):
            with self.subTest(cls=cls), self.assertRaisesRegex(ValueError, "EXACT_NATIVE_SWIFT_PEFT_CONFIG_CLASS"):
                accept([self.row(cls)], need)

    def test_wrong_semantics(self):
        for name, value in dict(r=8, lora_alpha=16, lora_dropout=float("nan"), bias="all",
                                inference_mode=True, modules_to_save=["extra"], task_type="SEQ_CLS",
                                target_modules="native[.]+").items():
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "EXACT_NATIVE_SWIFT_PEFT_CONFIG_SEMANTICS"):
                accept([self.row(**{name: value})], need)
        with self.assertRaisesRegex(ValueError, "EXACTLY_ONE_NATIVE_PEFT_CONFIG_CALL"):
            accept([self.row(), self.row()], need)

    def test_optimizer_implementation_unchanged(self):
        old, new = frozen_sources(), sources()
        self.assertEqual(set(new) - set(old), {"config_identity.py"})
        self.assertEqual({name for name in old if old[name] != new[name]}, {"activation.py", "probe.py"})
        left = old["probe.py"].partition(b"def run_probe(")[2].partition(b"def main(")[0]
        right = new["probe.py"].partition(b"def run_probe(")[2].partition(b"def main(")[0]
        self.assertTrue(left)
        self.assertEqual(left, right)


if __name__ == "__main__":
    unittest.main()
