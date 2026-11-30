"""Validate exact render and frozen physical order without launching training."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from freeze_inputs import ARROW_REQUEST, LR4, LR_AFTER4, ORDER_SHA, VIEW_SHA, order
from launch_bind import CALLBACK, CP, PLUGIN, resume_bind
from render import HERE, render


BASE = HERE.parents[2] / "local-only/vizwiz-v5-real-trainer-padding-and-cp3"


class Resume4(unittest.TestCase):
    def test_original_render_and_native_cli(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "new"
            pin = render(BASE / "overlay/vizwiz3_runtime_observer.py", out)
            self.assertEqual(pin, sha256((out / "SOURCE_FILES.json").read_bytes()).hexdigest())
            observer = (out / "vizwiz_cp4_observer.py").read_text(encoding="utf-8")
            self.assertIn("self.observe(3)", observer)
            self.assertIn('instance is self.cursor.actual_sampler', observer)
            self.assertIn('qualify_update(step, counters, rates, gradient, delta)', observer)
            original = json.loads((BASE / "compute/continuous-plan.json").read_bytes())["command"]
            argv = list(original)
            argv[argv.index("--external_plugins")+1] = "/vizwiz-framework/vlm/runtime/gemma_vizwiz_three_updates.py"
            argv[argv.index("--callbacks")+1] = "gemma_vizwiz_three_updates_witness"
            env, conf = {"NPROC_PER_NODE": "8"}, {"case": "T02.sft", "request": "a" * 32}
            bound, _, result = resume_bind(argv, env, conf, "/authority/resume4.json", "a" * 64, "b" * 64)
            self.assertEqual(bound[bound.index("--external_plugins") + 1], PLUGIN)
            self.assertEqual(bound[bound.index("--callbacks") + 1], CALLBACK)
            self.assertEqual(bound[bound.index("--resume_from_checkpoint") + 1], CP)
            self.assertEqual(bound[bound.index("--max_steps") + 1], "25")
            self.assertEqual(result["resume4_inputs_SHA256"], "a" * 64)
            with self.assertRaisesRegex(ValueError, "NO_CONFLICTING"):
                resume_bind([*argv, "--ignore-data-skip=true"], env, conf, "/authority/resume4.json", "a"*64, "b"*64)
            self.assertEqual(LR4, 9.829629131445342e-05)
            self.assertEqual(LR_AFTER4, 9.619397662556435e-05)

    def test_exact_projection_retains_next_occurrences_and_rejects_repeat(self):
        matrix = [list(range(rank, 800, 8)) for rank in range(8)]
        proof = dict(schema="gemma-vizwiz-native-arrow-occurrences-v2", request=ARROW_REQUEST,
                     actual_step="1103606.6072", view_SHA256=VIEW_SHA, native_order_SHA256=ORDER_SHA,
                     exact_native_full_table_and_training_shuffle=True, verified_ranks=8, verified_physical=800,
                     diagnostic_loader_workers=0, production_loader_workers=4,
                     logical_to_physical=list(reversed(range(800))), all_logical_by_rank=matrix,
                     first12_logical_by_rank=[rank[:12] for rank in matrix],
                     physical_source_line_SHA256=[f"{i%12:064x}" for i in range(800)])
        rows = order(proof)
        self.assertEqual([item["logical"] for item in rows[0][12:]], matrix[0][12:16])
        self.assertEqual(len({item["physical"] for rank in rows for item in rank[12:]}), 32)
        proof["all_logical_by_rank"][0][12] = 0
        with self.assertRaisesRegex(ValueError, "EXACT_ALL_800"):
            order(proof)


if __name__ == "__main__":
    unittest.main()
