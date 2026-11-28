import ast
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import bundle
import cache_route as cache

REPO = Path(__file__).resolve().parents[3]
REQUEST = "5" * 32
SCOPE = {"request": REQUEST, "label": bundle.NAMESPACE+REQUEST[:12], "port": 41177,
         "node": "f13r1n19", "parent": "1103606"}


def source_module(data, name):
    scope = {"__name__": name}
    exec(compile(data, name + ".py", "exec"), scope)
    return scope


class Tests(unittest.TestCase):
    def test_actual_generated_owner_and_worker(self):
        files = bundle.render()
        base, _ = bundle.base()
        self.assertEqual(files["off_callback.py"], base["off_callback.py"])
        self.assertEqual(files["reload_cp2.py"], base["reload_cp2.py"])
        import sys
        sys.path.insert(0, str(REPO / "code/bw1000/training-minicpm-off-native-two-updates-v1"))
        try:
            worker = source_module(files["render_worker.py"], "worker_render")
            module = ModuleType("render_worker")
            module.__dict__.update(worker)
            with patch.dict(sys.modules, {"render_worker": module}):
                owner = source_module(files["render_owner.py"], "owner_render")
        finally:
            sys.path.pop(0)
        controller = owner["render_owner"]((REPO / "tools/control_minicpm_usgs_pair_target_v3.py").read_bytes(),
                                             SCOPE, "a"*64)
        target = worker["render_worker"]((REPO / "code/bw1000/training-minicpm-usgs-exposure25-resume20-target-v2/worker.py").read_bytes(),
                                            SCOPE, "a"*64)
        self.assertIn(b"OFF_PRIVATE_CACHE_PLAN_OVERRIDE", target)
        self.assertIn(b"cache_route.py", target)
        self.assertIn(b"OFF_CACHE_NEW_COLD_STAGE", controller)
        fn = next(node for node in ast.parse(controller).body
                  if isinstance(node, ast.FunctionDef) and node.name == "gpu_command")
        root = PurePosixPath("/public/project/results")
        run = root / SCOPE["label"]
        scope = {"Path": PurePosixPath, "RESULTS": root, "RUN": run, "REQUEST": REQUEST, "WORKER_CLEANUP": 2080, "shlex": shlex}
        expr = ast.Module(body=[fn], type_ignores=[])
        exec(compile(expr, "owner.py", "exec"), scope)
        argv = scope["gpu_command"]({"path": str(run/"worker-config.json"), "SHA256": "b"*64}, 1789300)
        self.assertEqual(argv[1:5], ["exec", "--contain", "--rocm", "--no-home"])
        for src, dst in (("tmp", "/tmp"), ("var-tmp", "/var/tmp")):
            self.assertIn(f"{run}/native-scratch/{src}:{dst}:rw", argv)
        for name in ("view", "src", "framework"):
            self.assertIn(f"{run}/{name}:{run}/{name}:ro", argv)
        shell = argv[-1]
        self.assertLess(shell.index("cache_route.py"), shell.index("target-worker/worker.py"))
        self.assertTrue(all(f"{key}={value}" in shell for key, value in cache.ENV.items()))

    def test_guest_exact_bind_environment_and_cold_marker(self):
        env = dict(cache.ENV)
        env["HF_DATASETS_CACHE"] = "/shared"
        with self.assertRaisesRegex(ValueError, "PRIVATE_CACHE_ENV"):
            cache.check_environment(env)
        env = dict(cache.ENV, HUGGINGFACE_HUB_CACHE="/shared")
        with self.assertRaisesRegex(ValueError, "AMBIENT_SHARED_HF"):
            cache.check_environment(env)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp).resolve() / SCOPE["label"]
            (run / "view").mkdir(parents=True)
            view = b"{}\n"*800
            (run/"view/training800.jsonl").write_bytes(view)
            directory = lambda path: (1, 2 if path.name == "tmp" and path.as_posix() != "/var/tmp" else 3)
            def filesystem(path):
                return SimpleNamespace(f_flag=1 if Path(path).is_relative_to(run) else 0)
            mods = [patch.object(cache, "VIEW_SHA256", sha256(view).hexdigest()),
                    patch.object(cache, "directory", directory), patch.dict(os.environ, cache.ENV, clear=True),
                    patch.object(os, "statvfs", filesystem, create=True), patch.object(os, "ST_RDONLY", 1, create=True)]
            from contextlib import ExitStack
            with ExitStack() as stack:
                for mod in mods:
                    stack.enter_context(mod)
                cache.guest(run, REQUEST)
                value = json.loads((run/"native-cache-route.json").read_bytes())
                self.assertEqual(value["loaded_rows_in_this_probe"], 0)
                self.assertTrue(value["dataset_source_readonly"])
                with patch.object(cache, "directory", lambda path: (1, 9) if path.as_posix() == "/tmp" else directory(path)):
                    with self.assertRaisesRegex(ValueError, "PRIVATE_WRITABLE_SCRATCH_BIND"):
                        cache.guest(run, REQUEST)


if __name__ == "__main__":
    unittest.main()
