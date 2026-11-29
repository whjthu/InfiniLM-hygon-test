import ast
from pathlib import Path
from types import ModuleType
import unittest

from derive_owner import derive, WORKER_BINDINGS


OLD = Path(__file__).parent.with_name("training-llava-clevr-original5000-val16-owner-v4") / "host.py"


class TestDerivedOwner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = OLD.read_bytes()
        cls.derived = derive(cls.original)
        cls.module = ModuleType("derived_owner_test")
        cls.module.__file__ = str(OLD)
        exec(compile(cls.derived, str(OLD), "exec"), cls.module.__dict__)

    def test_resource_and_cleanup_guard_equivalence(self):
        def functions(raw):
            return {n.name: ast.dump(n) for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef)}

        old, new = functions(self.original), functions(self.derived)
        for name in ("physical", "no_occupancy", "prior_holder", "role_row", "release_document", "scope",
                     "compute", "wait_role", "proof", "short", "shape", "step_spec"):
            self.assertEqual(old[name], new[name], name)
        self.assertNotIn("predictions.jsonl", new["observe"])
        self.assertIn("INDEPENDENT_MATCHED_PRE_GPU_POST", new["observe"])
        self.assertIn("EOS_ARM_SEPARATE_READBACK", new["observe"])

    def test_new_namespace_and_exact_guest_mounts(self):
        mod = self.module
        request = "3" * 32
        self.assertEqual(mod.label(request), "llava-clevr-eos-runtime-v1-" + request[:12])
        self.assertEqual((mod.REQUESTS, mod.IMAGES), (WORKER_BINDINGS["REQUESTS"], WORKER_BINDINGS["IMAGES"]))
        args = mod.guest(Path("/new-source"), Path("/new-run"), Path("/private"), {"request": request}, "a" * 64)
        self.assertTrue(any(item.endswith(":/native-v4:ro") for item in args))
        self.assertIn("/new-source/exposed:/exposed:ro", args)
        self.assertNotIn("/llava-blind", " ".join(args))
        self.assertIn("/eos-diag/run_once.py", args)
        self.assertIn("/native-v4/llava_clevr_cp25_reload.py", args)
        self.assertEqual(mod.shape("gpu"), (8, 64000, 1, 30))

    def test_mutated_original_rejected_and_old_staging_disabled(self):
        with self.assertRaisesRegex(ValueError, "exact prior owner bytes required"):
            derive(self.original + b"\n")
        with self.assertRaisesRegex(ValueError, "EOS_STAGE_REQUIRES_PINNED_EXPOSED_PROJECTION"):
            self.module.stage(None)


if __name__ == "__main__":
    unittest.main()
