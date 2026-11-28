"""Probe observer uses real profile events inside bounded local call fixtures."""
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def load(name):
    path = HERE / (name + ".py")
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe = load("probe")
cache = load("private_cache")
renderer = load("render_worker")


class CacheTests(unittest.TestCase):
    def test_build_exact_private_environment_without_mutating_home(self):
        with TemporaryDirectory() as dirn:
            path = Path(dirn).resolve()
            env = {"HOME": "/old/home", "HF_DATASETS_CACHE": "/old/home/.cache", "TRANSFORMERS_CACHE": "/old/legacy"}
            # Windows mode bits on owned temp directories do not represent POSIX ownership.
            with patch.object(cache, "identity", side_effect=lambda p: {"path": str(p.resolve(strict=True))}):
                final, receipt = cache.configure(path, env)
                self.assertEqual(final["MODELSCOPE_CACHE"], str(path / "c/ms"))
                self.assertEqual(final["HF_DATASETS_CACHE"], str(path / "c/ds"))
                self.assertEqual(final["HF_HOME"], str(path / "c/hf"))
                self.assertNotIn("TRANSFORMERS_CACHE", final)
                self.assertEqual(final["HOME"], env["HOME"])
                self.assertNotEqual(final["HF_DATASETS_CACHE"], env["HF_DATASETS_CACHE"])
                self.assertTrue(receipt["scratch_initially_cold"])
                with self.assertRaises(FileExistsError):
                    cache.configure(path, env)

    def test_reject_if_cache_provider_imported(self):
        with patch.dict(sys.modules, {"datasets.builder": object()}):
            with self.assertRaisesRegex(ValueError, "CACHE_BEFORE_ANY_PROVIDER_IMPORT"):
                cache.configure(Path("/none"), {})

    def test_actual_profile_callbacks_use_exact_args(self):
        with TemporaryDirectory() as dirn:
            root = Path(dirn).resolve()
            ds = root / "ds"

            class ActualBuilder:
                def __init__(self, path):
                    self._cache_dir_root = path
                    self._cache_dir = path / "native"
                    self._cache_downloaded_dir = path / "dl"
                    os.makedirs(path)

            def builder(cache_dir=None):
                return ActualBuilder(ds if cache_dir is None else cache_dir)

            def front(cache_dir=None):
                return builder(cache_dir)

            events = []
            observer = probe.NativeCacheTrace(root, front, builder, ActualBuilder.__init__, events, ds)
            with observer.observing():
                self.assertEqual(front(cache_dir=ds)._cache_dir, ds / "native")
            report = observer.verify(ds, True)
            self.assertEqual(report["builder_mkdir_calls"], 1)
            self.assertFalse(events[0]["effective_arg"]["exists"])
            self.assertTrue(events[-1]["cache_root"]["exists"])
            events[0]["effective_arg"]["path_SHA256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "ORIGINAL_HF_BUILDER"):
                observer.verify(ds, True)
            args = [row["cache_dir_was_none"] for row in events if "cache_dir_was_none" in row]
            self.assertEqual(args, [False, False])
            self.assertIsNone(sys.getprofile())

    def test_escape_rejected_before_actual_mkdir(self):
        with TemporaryDirectory() as dirn:
            parent = Path(dirn).resolve()
            root = parent / "inside"
            root.mkdir()
            rejected = parent / "forbidden"

            class ActualBuilder:
                def __init__(self):
                    os.makedirs(rejected)

            def builder(cache_dir=None):
                return ActualBuilder()

            def front(cache_dir=None):
                return builder(cache_dir)

            observer = probe.NativeCacheTrace(root, front, builder, ActualBuilder.__init__, [], root)
            with observer.observing():
                with self.assertRaisesRegex(ValueError, "NATIVE_BUILDER_OUTSIDE_PRIVATE_SCRATCH"):
                    front()
            self.assertFalse(rejected.exists())

    def test_immutable_native_worker_render(self):
        original = renderer.BASE.read_bytes()
        files = renderer.render()
        body = files["owner.py"].decode()
        self.assertIn("env, cache_receipt = configure(scratch, env)", body)
        self.assertIn("8e44410c8bd4", body)
        self.assertLess(body.index("env, cache_receipt"), body.index("os.execve("))
        self.assertEqual(original, renderer.BASE.read_bytes())


if __name__ == "__main__":
    unittest.main()
