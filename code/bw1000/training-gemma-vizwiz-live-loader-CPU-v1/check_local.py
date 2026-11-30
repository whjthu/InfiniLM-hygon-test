import ast
from pathlib import Path
from types import SimpleNamespace
import json
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render
from scalar import projection


class TestVizWizGuard(unittest.TestCase):
    def test_projection_distinguishes_owner_wrapper_and_order(self):
        class Native:
            num_workers, in_order = 4, True

        class AcceleratorWrapper(Native):
            pass

        a = SimpleNamespace(dataloader_num_workers=4, max_steps=25, warmup_ratio=.03, warmup_steps=0,
                            gradient_accumulation_steps=4, per_device_train_batch_size=1,
                            bf16=True, padding_free=False, use_logits_to_keep=None)
        trainer = SimpleNamespace(template=SimpleNamespace(sequence_parallel_size=1))
        self.assertTrue(projection(trainer, Native(), a, Native)["would_accept_original_gate"])
        wrapped = projection(trainer, AcceleratorWrapper(), a, Native)
        self.assertFalse(wrapped["predicates"]["exact_swift_loader_type"])
        self.assertTrue(wrapped["predicates"]["actual_in_order_true"])
        trainer._prepare_inputs = lambda x: x
        changed = Native()
        changed.in_order = False
        state = projection(trainer, changed, a, Native)
        self.assertFalse(state["predicates"]["actual_in_order_true"])
        self.assertFalse(state["predicates"]["class_prepare_only"])

    def test_prospective_observer_has_bit_exact_original_guard_ast(self):
        def guard(source):
            tree = ast.parse(source)
            return next(ast.dump(node) for node in ast.walk(tree) if isinstance(node, ast.Call) and
                isinstance(node.func, ast.Name) and node.func.id == "need" and len(node.args) == 2 and
                isinstance(node.args[1], ast.Constant) and node.args[1].value == "EXACT_LIVE_VIZWIZ_SWIFT_8X1_GA4_NOMINAL25")

        self.assertEqual(guard(render.exact(render.ORIGINAL, render.ORIGINAL_SHA)), guard(render.prospective_overlay()))
        self.assertIn(b'callback.write("loader-gate-failure.json", witness)', render.prospective_overlay())

    def test_exact_cpu_render_and_cli(self):
        files = render.cpu()
        self.assertEqual(len(files), 9)
        manifest = json.loads(files["SOURCE_FILES.json"])
        self.assertFalse(manifest["training_ready"])
        self.assertEqual(manifest["previous_GPU_failed_step"], "1103606.6141")
        self.assertIn(b'trainer.get_train_dataloader()', files["diagnostic.py"])
        self.assertIn(b'cpu_trainer_constructor_called=False', files["probe.py"])
        self.assertNotIn(b'iter(loader)', files["diagnostic.py"])
        with tempfile.TemporaryDirectory() as work:
            target = Path(work) / "stage"
            render.write(target, files)
            proc = subprocess.run([sys.executable, "-B", str(target/"probe.py"), "--help"],
                                  capture_output=True, text=True, check=True)
            self.assertIn("--source-manifest-SHA256", proc.stdout)


if __name__ == "__main__":
    unittest.main()
