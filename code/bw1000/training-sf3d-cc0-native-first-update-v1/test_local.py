"""CPU fixture for the actual native parser plus disabled entry and step evidence checks."""
import ast
from importlib.util import spec_from_file_location, module_from_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def load(name):
    path = HERE / (name + ".py")
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


renderer = load("render")
gate = load("step_gate")


def config():
    return dict(max_steps=1, warmup_steps=0, checkpoint_steps=[1], learning_rate=.0001, validate_recovery=False,
                query_points=2048, seed=20260901, weight_decay=0.0, scalar_loss_weight=.25, max_grad_norm=1.0,
                sf3d_surface=dict(manifest=str(renderer.REAL / "train-manifest.json"), **gate.TRAIN),
                input_images=[str(renderer.REAL / (name + ".png")) for name in ("metal_tool_chest", "painted_wooden_stool")])


class GateTests(unittest.TestCase):
    def test_exact_existing_native_two_object_reader(self):
        files, result = renderer.render()
        key = "generation/src/gencuda/backends/surface_inputs.py"
        namespace = {"__file__": str(renderer.REAL / "surface_inputs.py"), "__name__": "actual_sf3d_native_reader"}
        exec(compile(files[key], key, "exec"), namespace)
        cfg = config()
        bound = namespace["load_surface"](cfg)
        self.assertEqual((bound["input_sha256"], bound["labels_sha256"]), (gate.INPUTS, gate.LABELS))
        self.assertEqual(len(bound["targets"]), 2)
        with self.assertRaisesRegex(ValueError, "configured native input order differs"):
            namespace["load_surface"](dict(cfg, input_images=list(reversed(cfg["input_images"]))))
        text = files[renderer.CLI].decode()
        self.assertLess(text.index("SOURCE_ONLY_RENDERER_REQUIRED_UNTIL_AUTHORIZED_ORIGINAL_WEIGHTS"),
                        text.index('stage = "configure_lease"'))
        backend = next(source for name, source in files.items() if name.endswith("/sf3d_surface_training.py"))
        tree = ast.parse(backend, feature_version=(3, 10))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_sf3d_training")
        names = [n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", None)
                 for n in ast.walk(function) if isinstance(n, ast.Call)]
        self.assertEqual(names.count("step"), 1)
        self.assertEqual(names.count("_sf3d_validate_cached_batches"), 1)
        self.assertEqual(names.count("_sf3d_capture_cached_batches"), 1)
        self.assertIs(result["GPU_GO"], False)

    def test_no_authority_before_any_device_or_weight(self):
        with self.assertRaisesRegex(ValueError, "NO_GPU_OR_STAGE_WITHOUT_EXACT_ROOT_APPROVAL"):
            with patch.object(gate, "read_json", side_effect=AssertionError("must not read missing grant")):
                gate.enter(gate.WEIGHTS, config(), Path("/new"), cards=[0])
        for options in (dict(max_steps=2), dict(learning_rate=0.0), dict(validate_recovery=True),
                        dict(resume_from_checkpoint="/old"), dict(checkpoint_steps=[20])):
            with self.assertRaisesRegex(ValueError, "EXACT_NATIVE_SINGLE_POSITIVE_UPDATE_RECIPE"):
                gate.validate_config(dict(config(), **options))

    def test_weight_failure_without_reading_any_weight_bodies(self):
        valid = config()
        valid["sf3d_first_positive"] = dict(authority="/approved", authority_SHA256="b" * 64)
        with TemporaryDirectory() as tmp:
            absent = Path(tmp).resolve() / "absent"
            approved = dict(grant="SF3D_ORIGINAL_WEIGHT_READ_AND_NATIVE_FIRST_UPDATE", request="a" * 32,
                            original_transfer_resolved=True, independent_full_sha_readback=True, root_GO=True,
                            ordinary_excluded=True, gpu_single_step_authorized=True, weights=str(absent),
                            output=str(Path("/new")), train_manifest_SHA256=gate.TRAIN["SHA256"], actual_card=0,
                            issued_epoch=8, deadline_epoch=16, files=gate.PINS)
            with patch.object(gate, "WEIGHTS", absent), patch.object(gate, "read_json", return_value=approved), patch.object(
                    gate.time, "time", return_value=12):
                with self.assertRaisesRegex(ValueError, "EXACT_ORIGINAL_WEIGHTS_NOT_STAGED"):
                    gate.enter(absent, valid, Path("/new"), cards=[0])

    def test_step_and_cache_metadata_boundaries(self):
        class AdamW:
            pass

        opt = AdamW()
        params = {str(i): object() for i in range(36)}
        opt.param_groups = [dict(params=list(params.values()), lr=.0001)]
        opt.state = {}
        torch = SimpleNamespace(optim=SimpleNamespace(AdamW=AdamW))
        named = list(params.items())
        self.assertEqual(gate.validate_before(1, opt, torch, named, 1.5, .1), [.0001])
        with self.assertRaisesRegex(ValueError, "FINITE_NATIVE_LOSS"):
            gate.validate_before(1, opt, torch, named, 1., 0.)
        opt.param_groups[0]["lr"] = 0.
        with self.assertRaisesRegex(ValueError, "ACTUAL_POSITIVE_FROZEN_LR"):
            gate.validate_before(1, opt, torch, named, 1., .1)
        observer = SimpleNamespace(state=dict(cache_fields_and_labels_validated=True, completed_objects=2,
            loaded_inputs_SHA256=gate.INPUTS, loaded_labels_SHA256=gate.LABELS, actual_query_points_per_object=2048))
        gate.cache_precondition(observer)
        observer.state["completed_objects"] = 1
        with self.assertRaisesRegex(ValueError, "ACTUAL_ORIGINAL_NATIVE_CACHE"):
            gate.cache_precondition(observer)
        opt.state = {value: dict(step=1) for value in params.values()}
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            progress = dict.fromkeys(params, 1)
            sha = gate.update_return(output, "a"*64, "b"*64, opt, named, progress, 1.5, .1, [.0001])
            record = json.loads((output / "first-positive-update.private.json").read_bytes())
            self.assertEqual(record["optimizer_state_tensors"], 36)
            self.assertEqual(len(sha), 64)
            with self.assertRaises(FileExistsError):
                gate.update_return(output, "a"*64, "b"*64, opt, named, progress, 1.5, .1, [.0001])


if __name__ == "__main__":
    unittest.main()
