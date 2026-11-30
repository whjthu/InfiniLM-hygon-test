"""Render the exact domain provider and exercise locality of the LR override."""
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

from experiment import BACKEND, CP10_BOUNDARY, apply_adamw, instrument, pair
from worker import REFERENCE_HELPER


HERE = Path(__file__).resolve().parent
BW = HERE.parent
PRIOR = BW / "training-vggt-r45-original1318-resume10-n19-v3"
CANONICAL = BW / "training-qwen-A100-first-updates-v1/deltas/generation/src/gencuda/backends/vggt_training.py"


class AdamWFixture:
    def __init__(self, fail=False):
        self.param_groups = [{"lr": 2e-5}]
        self.observed = []
        self.fail = fail

    def step(self):
        self.observed.append(self.param_groups[0]["lr"])
        if self.fail:
            raise RuntimeError("fixture failure")


class Experiment(unittest.TestCase):
    def test_exact_original_domain_source(self):
        self.assertEqual(sha256((PRIOR / "resume_bindings.py").read_bytes()).hexdigest(), REFERENCE_HELPER)
        spec = importlib.util.spec_from_file_location("vggt_domain_original", PRIOR / "domain_overlay.py")
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(PRIOR))
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path.pop(0)
        raw = module.render(CANONICAL.read_bytes())
        self.assertEqual(sha256(raw).hexdigest(), BACKEND)
        delta = instrument(raw)
        compile(delta, "<step11>", "exec")
        self.assertLess(delta.index(b"resume_boundary_validated = True"), delta.index(b"final_global_step, checkpoint_steps = 11"))
        self.assertEqual(delta.count(b"_step11_adamw("), 1)
        with self.assertRaisesRegex(ValueError, "EXACT_DEPLOYED_3493_BACKEND"):
            instrument(raw + b"\n")

    def test_one_call_at_requested_lr_and_rollback(self):
        torch = SimpleNamespace(optim=SimpleNamespace(AdamW=AdamWFixture))
        for rate in (2e-5, 1e-5):
            optimizer = AdamWFixture()
            self.assertEqual(apply_adamw(torch, optimizer, rate), rate)
            self.assertEqual(optimizer.observed, [rate])
            self.assertEqual(optimizer.param_groups[0]["lr"], 2e-5)
        optimizer = AdamWFixture(fail=True)
        with self.assertRaises(RuntimeError):
            apply_adamw(torch, optimizer, 1e-5)
        self.assertEqual(optimizer.param_groups[0]["lr"], 2e-5)
        with self.assertRaisesRegex(ValueError, "EXACT_ORIGINAL_RATE"):
            apply_adamw(torch, optimizer, 3e-5)

    def test_pair_distinguishes_actual_lr_and_changing_moments(self):
        common = dict(global_optimizer_step=11, next_global_optimizer_step=12, batch_cursor=2, optimizer_returned=True,
                      loss=1.0, grad_norm=.1, camera_head_grad_norm_before_clip=.2, input_SHA256="a" * 64,
                      head_before_SHA256="b" * 64)
        cp = dict(contract_SHA256="0" * 64, global_step=11, next_global_step=12, next_batch_cursor=3,
                  saved_optimizer_lr=2e-5, optimizer_SHA256="d" * 64, optimizer_placements_SHA256="e" * 64, rng_SHA256="f" * 64)
        def arm(pid, rate, after):
            return dict(process=pid, gpu_step="1103606.9900", request="7" * 32, assigned_PCI="0000:09:00.0",
                        restored=dict(full_boundary_SHA256=CP10_BOUNDARY, contract_SHA256="0" * 64),
                        checkpoint=dict(cp, model_SHA256=after * 64),
                        row=dict(common, applied_lr=rate, head_after_SHA256=after * 64))
        arms = dict(native=arm(1, 2e-5, "c"), half=arm(2, 1e-5, "d"))
        self.assertTrue(pair(arms, common)["qualified"])
        arms["half"]["checkpoint"]["optimizer_SHA256"] = "8" * 64
        self.assertFalse(pair(arms, common)["qualified"])
        arms["half"]["row"]["applied_lr"] = 2e-5
        with self.assertRaisesRegex(ValueError, "EXACT_POSITIVE_STEP11"):
            pair(arms, common)


if __name__ == "__main__":
    unittest.main()
