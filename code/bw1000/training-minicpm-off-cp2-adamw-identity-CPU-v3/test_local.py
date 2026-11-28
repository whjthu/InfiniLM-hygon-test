"""Exercise the frozen receipt and regex-type boundary without PEFT or GPU."""
from hashlib import sha256
import importlib
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main, mock

import bundle


class RegexGate(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        for name, raw in bundle.sources().items():
            (self.root / name).write_bytes(raw)
            self.addCleanup(sys.modules.pop, name.removesuffix(".py"), None)
        sys.path.insert(0, temp.name)
        self.addCleanup(sys.path.remove, temp.name)
        self.a = importlib.import_module("activation")
        self.regex = "^" + "x" * 141 + "$"

    def test_full_config_pin_and_regex_identity(self):
        source = self.root / "adapter_config.json"
        data = dict(inference_mode=True, modules_to_save=[], target_modules=self.regex, bias="none", task_type="CAUSAL_LM")
        raw = json.dumps(data).encode().ljust(1230, b" ")
        source.write_bytes(raw)
        pin = sha256(raw).hexdigest()
        pins = {"adapter_config.json": {"bytes": 1230, "SHA256": pin}}
        with mock.patch.object(self.a, "CP2_CONFIG_SHA", pin), mock.patch.object(self.a.order, "CP2", self.root):
            loaded = self.a.saved_configuration(pins)
            observed = self.a.target_regex_identity(loaded["target_modules"])
            self.assertEqual(observed["target_regex_characters"], 143)
            self.assertEqual(observed["target_regex_SHA256"], sha256(self.regex.encode()).hexdigest())
            self.assertNotIn(self.regex, json.dumps(observed))
            source.write_bytes(raw.replace(b"xxx", b"yxx", 1))
            with self.assertRaisesRegex(ValueError, "EXACT_STABLE_INPUT_SHA"):
                self.a.saved_configuration(pins)

    def test_parsed_type_and_bounded_digest(self):
        first = self.a.target_regex_identity(self.regex)
        self.a.verify_peft_target_regex(SimpleNamespace(target_modules=self.regex), first)
        self.assertTrue(first["PEFT_parsed_exact_regex_string"])
        with self.assertRaisesRegex(ValueError, "REGEX_TEXT_TYPE"):
            self.a.verify_peft_target_regex(SimpleNamespace(target_modules=[self.regex]), first)
        with self.assertRaisesRegex(ValueError, "REGEX_BYTES_DIFFER"):
            self.a.verify_peft_target_regex(SimpleNamespace(target_modules=self.regex.replace("x", "y", 1)), first)
        with self.assertRaisesRegex(ValueError, "REGEX_SYNTAX"):
            self.a.target_regex_identity("[" + "x"*142)

    def test_unchanged_native_training_copy_and_helper_files(self):
        old = runpy.run_path(str(bundle.V2 / "bundle.py"))["sources"]()
        current = bundle.sources()
        self.assertEqual({name for name in old if old[name] != current[name]}, {"activation.py", "probe.py"})
        a = "def validate_saved"
        b = "def training_model"
        text0, text1 = old["activation.py"].decode(), current["activation.py"].decode()
        self.assertEqual(text0[text0.index(a):text0.index(b)], text1[text1.index(a):text1.index(b)])
        self.assertIn(b"PEFT_parsed_exact_regex_string", current["activation.py"])
        self.assertIn(bundle.OLD_REQUEST.encode(), current["probe.py"])


if __name__ == "__main__":
    main()
