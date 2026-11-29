import ast
from hashlib import sha256
from pathlib import Path, PurePosixPath
import shlex
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import bundle
import qualify

REPO = Path(__file__).resolve().parents[3]
OLD_SCOPE = {"request": qualify.OLD_REQUEST, "parent": "1103606", "node": "f13r1n19", "port": 49337,
             "label": "training-minicpm-off-order2-cache-" + qualify.OLD_REQUEST[:12]}
OLD_STAGE = "8a40f9bbc04c6a03ef8d4e355d1f261f66a948af66a6e140568f385ecbcb39b8"


def owner_stage(files, scope):
    mods = {}
    for name in ("scope_contract", "render_worker", "render_owner"):
        module = ModuleType(name)
        with patch.dict(sys.modules, mods):
            exec(compile(files[name+".py"], name+".py", "exec"), module.__dict__)
        mods[name] = module
    owner = (REPO/"tools/control_minicpm_usgs_pair_target_v3.py").read_bytes()
    worker = (REPO/"code/bw1000/training-minicpm-usgs-exposure25-resume20-target-v2/worker.py").read_bytes()
    return mods["render_owner"].render_owner(owner, scope, OLD_STAGE), mods["render_worker"].render_worker(worker, scope, OLD_STAGE)


class Tests(unittest.TestCase):
    def test_disposable_layout_uses_byte_exact_original_actual_owner(self):
        raw, _ = owner_stage(bundle.baseline(), OLD_SCOPE)
        self.assertEqual(sha256(raw).hexdigest(), qualify.OLD_OWNER)
        root = PurePosixPath(qualify.ROOT.as_posix())
        old = root / "results" / OLD_SCOPE["label"]
        request = "a"*32
        scratch = root/"incoming"/("miopen-off-order2-zero-gres-"+request)
        argv = qualify.layout(raw, scratch, request, root=root, original=old)
        self.assertNotIn("--rocm", argv)
        self.assertIn(f"{old}:{old}:ro", argv)
        self.assertIn(f"{scratch}/native-scratch/tmp:/tmp:rw", argv)
        self.assertIn(f"{scratch}/native-scratch/var-tmp:/var/tmp:rw", argv)
        self.assertIn(f"{scratch}/native-scratch/miopen:{qualify.DEST}:rw", argv)
        self.assertIn("HF_DATASETS_CACHE=/tmp/cp3-cache/datasets", argv[-1])
        self.assertNotIn("cache_route.py", argv[-1])
        self.assertNotIn("target-worker/worker.py", argv[-1])
        self.assertNotIn("export HOME", argv[-1])
        with self.assertRaisesRegex(ValueError, "EXACT_ACTUAL_5637_OWNER"):
            qualify.layout(raw+b"\n", scratch, request, root=root, original=old)

    def test_native_owner_command_is_original_plus_only_narrow_bind_and_gate(self):
        old, _ = owner_stage(bundle.baseline(), OLD_SCOPE)
        pack = bundle.render()
        req = "b"*32
        scope = dict(OLD_SCOPE, request=req, label=bundle.NEW_LABEL+req[:12], port=49339)
        raw, worker = owner_stage(pack, scope)
        self.assertEqual(pack["off_callback.py"], bundle.baseline()["off_callback.py"])
        normal_run = PurePosixPath("/project/results/current")
        def command(body):
            fn = next(node for node in ast.parse(body).body
                      if isinstance(node, ast.FunctionDef) and node.name == "gpu_command")
            setup = dict(Path=PurePosixPath, RUN=normal_run, REQUEST=req, WORKER_CLEANUP=2080,
                         RESULTS=normal_run.parent, shlex=shlex)
            exec(compile(ast.Module(body=[fn], type_ignores=[]), "owner.py", "exec"), setup)
            return setup["gpu_command"]({"path": "/project/config.json", "SHA256": "a"*64}, 55)
        before, after = command(old), command(raw)
        added = f"{normal_run}/native-scratch/miopen:{qualify.DEST}:rw"
        index = after.index(added)
        self.assertEqual(before[:-1], after[:index-1]+after[index+1:-1])
        self.assertIn("HF_DATASETS_CACHE=/tmp/cp3-cache/datasets", after[-1])
        self.assertIn("miopen_route.py native", after[-1])
        self.assertIn("cache_route.py", after[-1])
        self.assertIn(b"private_lock.py", worker)
        self.assertNotIn("export HOME=", after[-1])

    def test_archive_exact_first_failing_path_and_helper(self):
        self.assertEqual(sha256((qualify.DEST+"/miopen-lockfiles").encode()).hexdigest(),
                         "802b69186f49785fa7ed54858923353654b8e68b677ba0b76aef977d3f829cb5")
        self.assertEqual(sha256(bundle.render()["private_lock.py"]).hexdigest(), bundle.MEMBERS["private_lock.py"])


if __name__ == "__main__":
    unittest.main()
