"""Local checks with the original validator and model-metadata fixtures."""
from hashlib import sha256
import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main, mock

import bundle


class ActivationTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name, raw in bundle.sources().items():
            (self.root / name).write_bytes(raw)
            self.addCleanup(sys.modules.pop, name.removesuffix(".py"), None)
        sys.path.insert(0, temporary.name)
        self.addCleanup(sys.path.remove, temporary.name)
        self.active = importlib.import_module("activation")
        self.probe = importlib.import_module("probe")

    def original_validator(self):
        path = bundle.HERE.parent / "training-minicpm-resume-witness-CPU-v1/vlm/runtime/minicpm_recipe_contract.py"
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(sha256(raw).hexdigest(), self.probe.VALIDATOR)
        ns = {}
        exec(compile(raw, str(path), "exec"), ns)
        return ns["validate_native_recipe"]

    @staticmethod
    def model(*entries):
        peft = SimpleNamespace(r=16, lora_alpha=32, lora_dropout=.05)
        return SimpleNamespace(active_adapter="default", peft_config={"default":peft},
                               named_parameters=lambda: iter(entries))

    def options(self):
        return SimpleNamespace(max_steps=25, gradient_accumulation_steps=4, per_device_train_batch_size=1,
                               warmup_steps=5, bf16=True)

    def test_original_line10_zero_and_non_lora_are_distinct(self):
        check = self.original_validator()
        with mock.patch.object(self.active.order,"put", return_value="x"):
            first = {}
            self.active.validate_saved(
                self.model(("core.lora_A.default.weight", SimpleNamespace(shape=(16,12), requires_grad=False))),
                self.options(), check, first, self.root)
            self.assertTrue(first["saved_adapter_activation"]["no_trainables"])
            self.assertEqual(first["saved_adapter_activation"]["non_lora_trainable_count"], 0)
            self.assertEqual(first["saved_original_validator"]["frames"][-1]["line"], 10)
            second = {}
            with self.assertRaisesRegex(ValueError, "SAVED_ADAPTER_HAS_NON_LORA"):
                self.active.validate_saved(
                    self.model(("core.weight", SimpleNamespace(shape=(16,12), requires_grad=True))),
                    self.options(), check, second, self.root)
            self.assertFalse(second["saved_adapter_activation"]["no_trainables"])
            self.assertEqual(second["saved_adapter_activation"]["non_lora_trainable_count"], 1)

    def test_saved_config_must_stay_exact_and_order_not_claimed(self):
        pin = {"adapter_config.json": {"bytes": 1230, "SHA256": self.active.CP2_CONFIG_SHA}}
        expected = {"inference_mode": True, "bias": "none", "modules_to_save": [],
                    "target_modules": [str(x) for x in range(143)], "task_type": "CAUSAL_LM"}
        import json
        with mock.patch.object(self.active.order, "read", return_value=json.dumps(expected).encode()) as reader:
            self.assertEqual(self.active.saved_configuration(pin), expected)
            self.assertEqual(reader.call_args.kwargs["exact"], 1230)
            expected["inference_mode"] = False
            reader.return_value = json.dumps(expected).encode()
            with self.assertRaisesRegex(ValueError, "EXACT_SAVED_4484_INFERENCE_CONFIGURATION"):
                self.active.saved_configuration(pin)

    def test_render_keeps_original_type_gate_and_separate_actual_projections(self):
        rendered = bundle.sources()
        self.assertEqual(len(rendered), 5)
        text = rendered["probe.py"].decode()
        self.assertIn('report["actual_TYPE"]', text)
        self.assertIn('report["actual_ORDER"]', text)
        self.assertIn('REAL_NATIVE_ADAMW_EMPTY_STATE', text)
        self.assertIn('production_identity_gate_changed=False', text)
        self.assertIn('actual_original_validator_returned', text)
        self.assertNotIn('torch.cuda.init()', text)


if __name__ == "__main__":
    main()
