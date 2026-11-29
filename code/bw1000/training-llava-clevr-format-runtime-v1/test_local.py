import ast
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest

import owner
import worker


NATIVE = Path(__file__).resolve().parent.with_name("training-llava-clevr-original5000-val16-native-v4")
EOS = Path(__file__).resolve().parent.with_name("training-llava-onevision-eos-runtime-v1")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RuntimeTest(unittest.TestCase):
    def test_only_add_private_text_at_validated_native_trace_boundary(self):
        import sys

        sys.path.insert(0, str(EOS))
        try:
            eos = load("tested_eos", EOS / "run_once.py")
        finally:
            sys.path.pop(0)
        preceding = eos.derive((NATIVE / "native.py").read_bytes())
        projected = worker.wrap_source(preceding)
        self.assertEqual(projected.replace('                    row["text"] = choice.message.content\n', ""), preceding)
        self.assertIn("trace.finish(current", projected)
        with self.assertRaisesRegex(ValueError, "EXACT_ONE_TRACE_RESULT_BOUNDARY"):
            worker.wrap_source(preceding.replace("row.update(trace.finish", "lost(trace.finish"))

    def test_slurm_scope_and_cleanup_unchanged(self):
        from hashlib import sha256

        eos_owner = EOS.with_name("training-llava-onevision-eos-owner-v1") / "derive_owner.py"
        val16_owner = EOS.with_name("training-llava-clevr-original5000-val16-owner-v4") / "host.py"
        original = load("tested_eos_owner", eos_owner).derive(val16_owner.read_bytes())
        derived = owner.derive(original)
        self.assertEqual(sha256((Path(__file__).parent / "worker.py").read_bytes()).hexdigest(), owner.WORKER_SHA)

        def functions(data):
            return {n.name: ast.dump(n) for n in ast.parse(data).body if isinstance(n, ast.FunctionDef)}

        old, new = functions(original), functions(derived)
        for name in ("physical", "no_occupancy", "prior_holder", "role_row", "release_document", "scope",
                     "compute", "wait_role", "proof", "short", "shape", "step_spec"):
            self.assertEqual(old[name], new[name], name)
        mod = ModuleType("derived_format_owner")
        mod.__file__ = "host.py"
        exec(compile(derived, "host.py", "exec"), mod.__dict__)
        argv = mod.guest(Path("/unused-stage"), Path("/out"), Path("/scratch"), {"request": "c" * 32}, "a" * 64)
        self.assertIn("/format-input", argv)
        self.assertIn("/format-worker/worker.py", argv)
        self.assertNotIn("/exposed", argv)
        self.assertEqual(mod.shape("gpu"), (8, 64000, 1, 30))

    def test_seal_keeps_missing_cells_and_no_text_in_summary(self):
        contract = load("fixture_contract", NATIVE / "contract.py")
        prompts = [dict(slot=i, pair=i // 2, variant=worker.VARIANTS[i % 2]) for i in range(32)]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            row = dict(weight="base", pair=0, variant="original", outcome="cap", generated_positions=128,
                       text="PRIVATE_TEST_VALUE")
            contract.put(folder / "base-00.json", contract.wire(dict(prediction=row, trace={"slot":0})))
            facts = dict(step="1103606.999", model_loads=1, actual_generate_calls=1, paired_equal_native_inputs=0,
                         adapter_tensors_verified=0)
            summary = worker.seal_result(folder, "abc", contract, prompts, facts, None)
            self.assertEqual((summary["planned"], summary["observed"], summary["completed"]),(64,1,False))
            self.assertEqual(sum(c["missing"] for c in summary["counts"].values()), 63)
            self.assertEqual(summary["counts"]["base.original"]["cap"], 1)
            self.assertNotIn("PRIVATE_TEST_VALUE", json.dumps(summary))
            self.assertEqual(json.loads((folder / "predictions.private.jsonl").read_bytes())["text"], "PRIVATE_TEST_VALUE")


if __name__ == "__main__":
    unittest.main()
