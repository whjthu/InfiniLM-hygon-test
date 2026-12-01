"""Focused offline checks of the frozen context and three-arm evidence comparison."""
import ast
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import continuity as candidate


ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "code/bw1000/training-sdxl-ratchet-cp3-to4-prebind-v2"
ROLES = ["view-02-rgb.png", "view-01-rgb.png", "view-00-rgb.png"]


def project(role, pixel):
    return dict(role=role, pixels=pixel, tokens=["T1", "T2"],
                original_sizes=[[256, 256]], crop_top_lefts=[[0, 0]])


def records():
    baseline, next_ref = project(ROLES[0], "control"), project(ROLES[2], "reference")
    old = dict(resumed_first=baseline, uninterrupted_metadata_first=next_ref)
    common = dict(starting_cpu_state={"iteration": 0, "rng": "before"},
                  cpu_before_iterator={"iteration": 0, "rng": "before"}, generator_binding={"one": True},
                  starting_private_generator="seed20260911")
    return old, {
        "reference": dict(common, pid=101, first=next_ref.copy(), generator_at_handoff="candidate",
                          generator_before_iterator="candidate",
                          exhausted_epoch0=[{"role": role} for role in ROLES]),
        "unchanged": dict(common, pid=102, first=baseline.copy(), generator_before_iterator="seed20260911"),
        "injected": dict(common, pid=103, first=next_ref.copy(), generator_before_iterator="candidate"),
    }


class ContinuityTest(unittest.TestCase):
    def test_source_pins_and_true_reuse_of_native_restore_through_sampler_setup(self):
        for path, (size, digest) in candidate.PINS.items():
            raw = (V2 / path).read_bytes()
            self.assertEqual((len(raw), sha256(raw).hexdigest()), (size, digest))
        source = candidate.context_source((V2 / "prebind.py").read_bytes())
        tree = ast.parse(source)
        compile(tree, "<transformed-frozen-v2>", "exec")
        self.assertEqual(len([n for n in ast.walk(tree) if isinstance(n, ast.Call)
                              and isinstance(n.func, ast.Attribute) and n.func.attr == "restore"]), 1)
        self.assertIn("EXACT_CPU_RNG_RESTORED_AND_GENERATOR_UNCHANGED", source)
        self.assertIn("raw_loader.generator is raw_loader.sampler.generator is generator", source)
        self.assertNotIn("set_state", source)
        with self.assertRaisesRegex(ValueError, "EXACT_V2_CONTEXT_ANCHORS"):
            candidate.context_source(b"unbound")

    def test_actual_historical_projection_bytes_pin_and_roles(self):
        path = ROOT / "results/bw1000/2026-12-01/training-sdxl-cp4-original3754-actual-sampler-drift.json"
        raw = path.read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), "b8b6b4bc105e75ae4816e610ed5e8be45a57417d6281e9495b2ddf6d120799a9")
        result = json.loads(raw)
        comparison = result["same_image_projected_input"]
        self.assertEqual({result["original_probe"], result["prospective_scope"]}, candidate.PRIOR_IDS)
        self.assertEqual((comparison["terminal"][0], comparison["prebind_SHA256"]),
                         (candidate.PRIOR_STEP, candidate.PRIOR_PIN))
        self.assertEqual([comparison["resumed_role"], comparison["continuous_role"]], [ROLES[0], ROLES[2]])

    def test_full_projection_matches_with_only_generator_change(self):
        old, arms = records()
        result = candidate.verdict(SimpleNamespace(PAST_ROLES=ROLES), old, arms)
        self.assertEqual(result["outcome"], "MATCHED_NOMINAL_REFERENCE")
        self.assertEqual({key for key, same in result["unchanged_vs_continuous"].items() if not same}, {"role", "pixels"})
        self.assertTrue(all(result["injected_vs_continuous"].values()))
        self.assertFalse(result["historical_private_generator_state_known"])

    def test_forged_same_role_wrong_tensor_epoch_or_old_comparison_remains_inconclusive(self):
        for mutation in ("pixels", "tokens", "original_sizes", "crop_top_lefts", "iteration", "control"):
            with self.subTest(mutation=mutation):
                old, arms = records()
                if mutation == "iteration":
                    arms["injected"]["cpu_before_iterator"] = {"iteration": 1, "rng": "before"}
                elif mutation == "control":
                    arms["unchanged"]["first"] = arms["injected"]["first"]
                else:
                    arms["injected"]["first"][mutation] = None
                result = candidate.verdict(SimpleNamespace(PAST_ROLES=ROLES), old, arms)
                self.assertEqual(result["outcome"], "INCONCLUSIVE_SINGLE_VARIABLE_CANDIDATE")

    def test_requires_actual_prepared_sampler_identity(self):
        generator, extra = object(), object()
        sampler = SimpleNamespace(generator=generator)
        batch = SimpleNamespace(sampler=sampler)
        base = SimpleNamespace(batch_sampler=batch, generator=generator)
        loader = SimpleNamespace(batch_sampler=batch, base_dataloader=base, synchronized_generator=generator)
        raw = SimpleNamespace(sampler=sampler, generator=generator)
        self.assertEqual(candidate.loader_binding(raw, loader, generator)["synchronized_generator"], "same")
        loader.synchronized_generator = extra
        with self.assertRaisesRegex(ValueError, "EXACT_PREPARED_LOADER_CONSUMES"):
            candidate.loader_binding(raw, loader, generator)
        loader.synchronized_generator = generator
        batch.sampler = SimpleNamespace(generator=extra)
        with self.assertRaisesRegex(ValueError, "EXACT_PREPARED_LOADER_CONSUMES"):
            candidate.loader_binding(raw, loader, generator)


if __name__ == "__main__":
    unittest.main()
