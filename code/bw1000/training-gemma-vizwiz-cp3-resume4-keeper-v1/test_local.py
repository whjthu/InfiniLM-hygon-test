"""Exercise the exact v5 derivation and frozen input/partial denominator boundaries."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from render import HERE, render


V5 = HERE.parents[2] / "local-only/vizwiz-v5-real-trainer-padding-and-cp3"
REQUEST = "efdeb7c6b2714ca08b6d87663b3be548"


class Keeper(unittest.TestCase):
    def test_real_v5_derive_and_new_cli(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root).resolve() / "out"
            result = render(V5, out)
            self.assertEqual(result["members"], 28)
            self.assertEqual(result["manifest_SHA256"], sha256((out / "SOURCE_FILES.json").read_bytes()).hexdigest())
            self.assertEqual(result["compute_SHA256"], sha256((out / "compute/SOURCE_FILES.json").read_bytes()).hexdigest())
            for name in ("compute/reduce.py", "compute/continuous-plan.json", "base/controller.py"):
                self.assertEqual((V5 / name).read_bytes(), (out / name).read_bytes())
            for arguments in (["run", "--help"], ["preview-overlay", "--help"], ["prepare-preview", "--help"]):
                check = subprocess.run([sys.executable, "-I", "-S", "-B", str(out / "keeper.py"), *arguments],
                                       check=True, capture_output=True)
                self.assertIn(b"--binding-sha", check.stdout)
            host = (out / "keeper.py").read_text(encoding="utf-8")
            self.assertIn('("training-gemma-vizwiz-cp3-resume4-" + request)', host)
            self.assertIn('"vizwiz-cp4-overlay-preflight-" + probe[:12]', host)
            self.assertIn("b\"gemma_vizwiz_resume4_witness\" in args_bytes", host)
            self.assertIn("controller.execute_step", host)
            worker = (out / "compute/worker.py").read_text(encoding="utf-8")
            self.assertLess(worker.index("approved_config(original_config"), worker.index("resume_bind(argv"))
            self.assertLess(worker.index("cp4_gate.mounted(frozen_input_sha"), worker.index("os.execve"))

    def test_binding_and_partial_reducer_keep_full_denominator(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root).resolve() / "out"
            render(V5, out)
            sys.path.insert(0, str(out / "compute"))
            try:
                from cp4_gate import binding_shape
                import freeze_inputs as inputs
                from cp4_reduce import run
            finally:
                sys.path.pop(0)
            value = dict(schema="vizwiz-native-cp3-resume4-inputs-v1", request=REQUEST,
                         original_request=inputs.ORIGINAL, checkpoint=str(inputs.CHECKPOINT),
                         original_CP3_reader_stdout_SHA256=inputs.OPEN_SHA, arrow_SHA256=inputs.ARROW_SHA,
                         training_READY=False, nominal_steps=25, planned_actual_updates=1, skipped_per_rank=12,
                         new_per_rank=4, files={k: {"bytes": 1, "SHA256": "a" * 64} for k in inputs.MEMBERS},
                         first16_by_rank=[[None] * 16 for _ in range(8)], expected_rank_state=[{}] * 8)
            self.assertIs(binding_shape(value, REQUEST), value)
            with self.assertRaisesRegex(ValueError, "EXACT_FROZEN_CP3"):
                binding_shape(value, "0" * 32)
            target = Path(root).resolve() / "binding.json"
            raw = (json.dumps(value) + "\n").encode()
            target.write_bytes(raw)
            result = run(SimpleNamespace(binding=target, binding_sha=sha256(raw).hexdigest(),
                                        request=REQUEST, train=target.parent / "absent"))
            self.assertEqual((result["planned_ranks"], result["planned_forward_occurrences"],
                              result["planned_optimizer_boundaries"]), (8, 32, 1))
            self.assertEqual(len(result["ranks"]), 8)
            self.assertFalse(result["native_training_contract_passed"])
            self.assertIsNone(result["actual_updates"])


if __name__ == "__main__":
    unittest.main()
