"""Offline tests of the actual source renderer and experiment boundaries."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import derive
import pair


class FixtureMuon:
    def __init__(self, fail=False):
        self.param_groups = [{"lr": 1e-5, "params": [object()], "momentum": .95}]
        self.observed = []
        self.fail = fail

    def step(self):
        self.observed.append(self.param_groups[0]["lr"])
        if self.fail:
            raise RuntimeError("native step failure")


class Checks(unittest.TestCase):
    def test_actual_original_source_only_derivation(self):
        derive.original_evidence()
        repo = derive.HERE.parents[2]
        path = (repo / "local-only/common-training-zimage-native-recovery-v1/worktree/generation/src/gencuda"
                / "backends/hunyuanvideo_training_walltime.py")
        raw = path.read_bytes()
        body = derive.derive(raw)
        compile(body, "<real native derived body>", "exec")
        self.assertIn(b"resume_checkpoint.restore_checkpoint(", body)
        self.assertIn(b"loss.backward()", body)
        self.assertIn(b"clip_grad_norm_(trainable, max_grad_norm)", body)
        self.assertIn(b"_pair.run_pair", body)
        self.assertNotIn(b"for global_step in range", body)
        with self.assertRaisesRegex(ValueError, "EXACT_ORIGINAL_2331"):
            derive.derive(raw+b"\n")

    def test_native_rate_only_and_restore_even_on_failure(self):
        for factor in (1., .5):
            optimizer = FixtureMuon()
            self.assertEqual(pair.apply_muon(optimizer, factor, (1e-5,)), (1e-5 * factor,))
            self.assertEqual(optimizer.observed, [1e-5 * factor])
            self.assertEqual(optimizer.param_groups[0]["lr"], 1e-5)
        optimizer = FixtureMuon(fail=True)
        with self.assertRaisesRegex(RuntimeError, "native step failure"):
            pair.apply_muon(optimizer, .5, (1e-5,))
        self.assertEqual(optimizer.observed, [5e-6])
        self.assertEqual(optimizer.param_groups[0]["lr"], 1e-5)
        with self.assertRaisesRegex(ValueError, "EXACT_RESTORED_MUON"):
            pair.apply_muon(optimizer, .5, (3e-5,))
        self.assertEqual(len(optimizer.observed), 1)

    def test_join_rejects_different_gradient_and_wrong_historical_reference(self):
        reference = {"loss": .8, "grad_norm": .2}
        control = {**reference, "applied_lr": [1e-5], "operands_SHA256": "o", "clipped_gradients_SHA256": "g",
                   "starting_adapter_SHA256": "a", "starting_state_SHA256": "s", "starting_RNG_SHA256": "r",
                   "ending_RNG_SHA256": "rr", "ending_adapter_SHA256": "end"}
        half = {**control, "applied_lr": [5e-6], "ending_adapter_SHA256": "half"}
        pair.join(control, half, reference)
        damaged = deepcopy(half)
        damaged["clipped_gradients_SHA256"] = "bad"
        with self.assertRaisesRegex(ValueError, "EXACT_PAIRED"):
            pair.join(control, damaged, reference)
        with self.assertRaisesRegex(ValueError, "EXACT_ORIGINAL"):
            pair.join(control, half, dict(reference, loss=.9))


if __name__ == "__main__":
    unittest.main()
