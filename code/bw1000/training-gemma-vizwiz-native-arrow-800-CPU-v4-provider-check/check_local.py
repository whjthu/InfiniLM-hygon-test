"""Check source and live-object identity gates without loading target runtime."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import unittest

import verify_provider as verify


@dataclass
class TrainingArguments:
    use_cpu: bool = True
    bf16: bool = True


TrainingArguments.__module__ = "transformers.training_args"


@dataclass
class EffectiveArguments(TrainingArguments):
    pass


class Checks(unittest.TestCase):
    def test_independent_mount_receipt_remains_candidate_only(self):
        root = Path(__file__).resolve().parents[3]
        original = root / "results/bw1000/2026-11-30/training-reserve-vizwiz-6042-arrow-transformers-binding.json"
        body = original.read_bytes()
        self.assertEqual(sha256(body).hexdigest(), verify.ARCHIVE_PIN)
        record = json.loads(body)
        self.assertEqual(record["guard_expected"], verify.ORIGINAL_V3_PIN)
        self.assertEqual({key: record["target_mounted_source_readback"][key] for key in verify.CANDIDATE}, verify.CANDIDATE)
        self.assertNotEqual(verify.ORIGINAL_V3_PIN, verify.CANDIDATE)
        self.assertEqual(record["rank_outcomes"]["arrow_completed"], 0)

    def test_natively_bound_mro_and_false_cpu_option(self):
        self.assertIn("transformers.training_args.TrainingArguments",
                      verify.runtime_type(EffectiveArguments(), TrainingArguments))
        for value in (EffectiveArguments(use_cpu=False), EffectiveArguments(bf16=False)):
            with self.assertRaisesRegex(ValueError, "REAL_PARSED_CPU_BF16"):
                verify.runtime_type(value, TrainingArguments)
        other = dataclass(type("TrainingArguments", (), {"__module__": "transformers.training_args",
                          "__annotations__": {"use_cpu": bool, "bf16": bool}}))
        with self.assertRaisesRegex(ValueError, "DATACLASS_ALIAS"):
            verify.runtime_type(other(True, True), TrainingArguments)

    def test_static_field_shape_must_be_unique(self):
        self.assertEqual(verify.structural_use_cpu(b"class TrainingArguments:\n use_cpu: bool = False\n"), 2)
        for source in (b"class Other:\n use_cpu: bool = False\n",
                       b"class TrainingArguments:\n use_cpu: bool = False\n use_cpu: bool = True\n",
                       b"class TrainingArguments:\n use_cpu = False\n"):
            with self.assertRaises(ValueError):
                verify.structural_use_cpu(source)


if __name__ == "__main__":
    unittest.main()
