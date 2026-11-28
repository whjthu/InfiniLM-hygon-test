"""Local structural checks for the source-pinned native object projection."""
import importlib
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main, mock

import bundle


class Checks(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        for name, raw in bundle.sources().items():
            (self.root / name).write_bytes(raw)
            self.addCleanup(sys.modules.pop, name.removesuffix(".py"), None)
        sys.path.insert(0, str(self.root))
        self.addCleanup(sys.path.remove, str(self.root))
        self.x = importlib.import_module("projection")

    def test_literal_native_write_positions_are_verified(self):
        body = b"""class ModelLoader:
    def load(self):
        model_dir = self.model_info.model_dir
    def _postprocess_model(self, model, model_dir):
        model.model_info = self.model_info
        model.model_meta = self.model_meta
        model.model_dir = model_dir
        fake_ze_ro_initialization()
"""
        need = [(5, "model.model_info", "self.model_info"), (6, "model.model_meta", "self.model_meta"),
                (7, "model.model_dir", "model_dir")]
        self.x.exact_assignments(body, "ModelLoader", "_postprocess_model", tuple(need))
        self.x.exact_assignments(body, "ModelLoader", "load", ((3, "model_dir", "self.model_info.model_dir"),))
        with self.assertRaisesRegex(ValueError, "METADATA_ASSIGNMENTS"):
            self.x.exact_assignments(body.replace(b"model.model_meta = self.model_meta",b"model.model_meta = other"),
                                     "ModelLoader", "_postprocess_model", tuple(need))

    def test_nested_live_call_shape_and_exact_shared_object_identity(self):
        x = self.x
        class Info:
            config = SimpleNamespace(model_type="minicpmv4_6")
            model_dir = str(self.root)
        class Meta:
            template = "minicpmv4_6"
        class BaseLoader:
            def load(self):
                model_dir = self.model_info.model_dir
                return self._postprocess_processor(self.processor)
            def _postprocess_processor(self, processor):
                tokenizer = processor.tokenizer
                tokenizer.model_info = self.model_info
                tokenizer.model_meta = self.model_meta
                return processor
        class Registered(BaseLoader):
            pass
        loader = Registered()
        loader.model_info, loader.model_meta = Info(), Meta()
        loader.processor = SimpleNamespace(tokenizer=SimpleNamespace(), model_info=loader.model_info,
                                           model_meta=loader.model_meta)
        def call(*args, **kwargs):
            self.assertIs(kwargs["load_model"], False)
            return None, loader.load()
        torch = SimpleNamespace(bfloat16=object())
        with mock.patch.object(x, "verified_provider", return_value=(BaseLoader, Registered, Info, Meta)), \
                mock.patch.object(x.order, "PROCESSOR", self.root):
            rec = {}
            _, proc, binding = x.observe_processor(call, torch, rec)
            self.assertIs(binding.model_info, proc.model_info)
            self.assertIs(binding.model_meta, proc.tokenizer.model_meta)
            self.assertFalse(rec["native_metadata_provider_binding"]["whole_model_postprocess_executed"])
            loader.processor.model_meta = Meta()
            with self.assertRaisesRegex(ValueError, "SAME_SWIFT"):
                x.observe_processor(call, torch, {})

    def test_meta_projection_rejects_conflicts_before_any_assignment(self):
        x = self.x
        class ToyMeta:
            config = SimpleNamespace(model_type="minicpmv4_6")
            def parameters(self):
                return [SimpleNamespace(device=SimpleNamespace(type="meta"))]
        torch = SimpleNamespace(nn=SimpleNamespace(Module=ToyMeta))
        core = ToyMeta()
        info = SimpleNamespace(config=core.config)
        meta = object()
        proc = SimpleNamespace(model_info=info, model_meta=meta)
        code = x.NativeBinding(info, meta, str(self.root))
        core.model_meta = object()
        with self.assertRaisesRegex(ValueError, "ATTRIBUTE_CONFLICT"):
            x.bind_native(core, torch, ToyMeta, proc, code)
        self.assertFalse(hasattr(core, "model_info"))
        core = ToyMeta()
        x.bind_native(core, torch, ToyMeta, proc, code)
        self.assertIs(core.model_info, info)
        self.assertIs(core.model_meta, meta)
        self.assertEqual(core.model_dir, str(self.root))

    def test_parent_regex_and_identity_predicates_remain_frozen(self):
        old = runpy.run_path(str(bundle.V3 / "bundle.py"))["sources"]()
        actual = bundle.sources()
        self.assertEqual({n for n in old if old[n] != actual[n]}, {"activation.py", "probe.py"})
        self.assertIn(b"verify_peft_target_regex", actual["probe.py"])
        self.assertIn(b"production_identity_gate_changed=False", actual["probe.py"])
        self.assertIn(b"REAL_NATIVE_ADAMW_EMPTY_STATE", actual["probe.py"])
        self.assertIn(b"projection.bind_native", actual["activation.py"])


if __name__ == "__main__":
    main()
