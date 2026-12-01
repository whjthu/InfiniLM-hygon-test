"""Exercise native-shaped call boundaries locally without importing a device runtime."""
from hashlib import sha256
import json
from pathlib import Path
import random
from types import SimpleNamespace
import unittest

from device_boundary import CPUDeviceBoundary, RNG_LINE, valid_receipt
from entry import authority
import prebind


def fixture(route="one", origin_line=RNG_LINE):
    forwarded = []
    cuda = SimpleNamespace(_lazy_init=lambda: forwarded.append("lazy"),
                           set_rng_state_all=lambda *args: forwarded.append("rng"),
                           initialized=False)
    cuda.is_initialized = lambda: cuda.initialized
    torch = SimpleNamespace(cuda=cuda)
    rng = random.Random()
    saved = random.Random(20260911).getstate()
    env = dict(torch=torch, restore_cpu=lambda: rng.setstate(saved))
    lines = [
        "def load_accelerator_state(checkpoint):",
        "    assert checkpoint == '/original-state/checkpoint-3'",
        "    restore_cpu()",
        "    for _ in range(" + ("2" if route == "two" else "1") + "):",
        "        try:",
        {
            "none": "            pass",
            "lazy": "            torch.cuda._lazy_init()",
            "other": "            torch.cuda.set_rng_state_all(None)",
        }.get(route, "            torch.cuda.set_rng_state_all([b'opaque-state'])"),
        "        except Exception:",
        "            pass",
        "class Accelerator:",
        "    def load_state(self, checkpoint):",
        "        load_accelerator_state(checkpoint)",
    ]
    exec(compile("\n" * (origin_line - 6) + "\n".join(lines), "<native-shaped-fixture>", "exec"), env)
    cls = env["Accelerator"]
    guard = CPUDeviceBoundary(torch, cls, env["load_accelerator_state"], "/original-state/checkpoint-3")
    return guard, cls(), cuda, rng, saved, forwarded


class TestDeviceBoundary(unittest.TestCase):
    def test_no_call_and_one_call_both_preserve_cpu_restore(self):
        for route, count in (("none", 0), ("one", 1)):
            with self.subTest(route=route):
                boundary, accelerator, _, rng, saved, forwarded = fixture(route)
                boundary.restore(accelerator)
                self.assertEqual(rng.getstate(), saved)
                evidence = boundary.verify()
                self.assertTrue(valid_receipt(evidence))
                self.assertEqual(evidence["native_device_rng_attempts_blocked"], count)
                self.assertEqual(forwarded, [])

    def test_swallowed_lazy_second_and_wrong_line_calls_still_fail(self):
        for route, line, expected_key in (
            ("lazy", RNG_LINE, "lazy_init_attempts"),
            ("two", RNG_LINE, "out_of_window_or_unexpected_rng_attempts"),
            ("one", RNG_LINE + 1, "out_of_window_or_unexpected_rng_attempts"),
        ):
            with self.subTest(route=route, line=line):
                boundary, accelerator, _, rng, saved, forwarded = fixture(route, line)
                boundary.restore(accelerator)
                self.assertEqual(rng.getstate(), saved)
                with self.assertRaisesRegex(ValueError, f"'{expected_key}': 1"):
                    boundary.verify()
                self.assertEqual(forwarded, [])

    def test_exact_provider_function_outside_window_does_not_qualify(self):
        boundary, accelerator, _, _, _, forwarded = fixture()
        boundary.native_restore("/original-state/checkpoint-3")
        boundary.restore(accelerator)
        with self.assertRaisesRegex(ValueError, "'out_of_window_or_unexpected_rng_attempts': 1"):
            boundary.verify()
        self.assertEqual(forwarded, [])

    def test_existing_initialized_state_hook_mutation_and_reentry_fail(self):
        boundary, accelerator, cuda, _, _, _ = fixture()
        boundary.restore(accelerator)
        with self.assertRaisesRegex(ValueError, "EXACT_ONE_FROZEN"):
            boundary.restore(accelerator)
        cuda.initialized = True
        with self.assertRaisesRegex(ValueError, "'device_initialized': True"):
            boundary.verify()
        cuda.initialized = False
        cuda._lazy_init = lambda: None
        with self.assertRaisesRegex(ValueError, "EXACT_NO_UNEXPECTED_GPU_ACTIVITY"):
            boundary.verify()

    def test_native_alias_and_instance_override_fail_closed(self):
        boundary, accelerator, _, _, _, _ = fixture()
        accelerator.load_state = lambda path: None
        with self.assertRaisesRegex(ValueError, "EXACT_ONE_FROZEN"):
            boundary.restore(accelerator)
        with self.assertRaisesRegex(ValueError, "EXACT_FROZEN_CPU_DEVICE_BOUNDARY_PROVIDERS"):
            CPUDeviceBoundary(boundary.native_restore.__globals__["torch"], type(accelerator),
                              lambda: None, boundary.checkpoint)

    def test_independent_consumer_rejects_missing_or_widened_device_receipt(self):
        boundary, accelerator, _, _, _, _ = fixture()
        boundary.restore(accelerator)
        probe_req, scope = "2" * 32, "1" * 32
        pins = lambda records: {n: dict(bytes=k, SHA256=v) for n, (k, v) in records.items()}
        exposure = dict(role="focused-test-only")
        probe = dict(scope=scope, prior_CP3_request=prebind.ORIGINAL, prior_result_SHA256=prebind.CP3_RESULT,
                     probe_request=probe_req, actual_zero_GRES_step="1194900.4000",
                     prior_CP3_members=pins(prebind.CP3_PINS), provider_files=pins(prebind.PROVIDERS),
                     logical_epoch=1, skipped_batches=0, index_in_loader=0, workers=2,
                     saved_accelerator_step=0, nominal_steps=25, device_RNG_applied=False,
                     uninterrupted_metadata_first_epoch=prebind.PAST_ROLES, actual_optimizer_updates=0,
                     resumed_first=exposure, uninterrupted_metadata_first=exposure, input_drift=False)
        row = [probe["actual_zero_GRES_step"], "sdxl-ratchet-cp4-prebind-" + probe_req[:12],
               "COMPLETED", "0:0", "12", prebind.NODE, "cpu=2,mem=16G,node=1",
               "2026-12-01T07:00:00", "2026-12-01T07:00:12"]
        digest = "a" * 64
        proof = dict(probe=probe, accounting=row, probe_SHA256=digest)
        with self.assertRaisesRegex(ValueError, "EXACT_CP3_PREBIND"):
            authority(proof, digest, scope)
        probe["device_boundary"] = boundary.verify()
        self.assertEqual(authority(proof, digest, scope), exposure)
        probe["device_boundary"]["native_device_rng_attempts_blocked"] = 2
        with self.assertRaisesRegex(ValueError, "EXACT_CP3_PREBIND"):
            authority(proof, digest, scope)
        probe["device_boundary"]["native_device_rng_attempts_blocked"] = 1
        probe["probe_request"] = prebind.FAILED_PROBE
        with self.assertRaisesRegex(ValueError, "EXACT_CP3_PREBIND"):
            authority(proof, digest, scope)

    def test_actual_provider_projection_and_frozen_trainer_slice(self):
        root = Path(__file__).resolve().parents[3]
        terminal = root / "results/bw1000/2026-12-01/training-sdxl-cp4-sampler-original3753-device-rng-guard-terminal.json"
        receipt = json.loads(terminal.read_bytes())["checkpoint_provider_read_only"]
        self.assertEqual(receipt["original_step"], "1194900.3753")
        self.assertEqual(receipt["provider_SHA256"], prebind.PROVIDERS["checkpointing.py"][1])
        self.assertEqual(receipt["native_RNG_restore"], [
            dict(CPU_RNG_restore_in_same_try=True, call_count=1, call_lines=[RNG_LINE], except_collection=["Exception"])])
        self.assertTrue(receipt["native_rng_called_in_runtime_unobserved"])
        trainer = (root / "local-only/training-sdxl-style18-public-candidate-cli-v1-original/candidate-source-root/"
                   "examples/text_to_image/train_text_to_image_lora_sdxl.py")
        extracted = prebind.extract(trainer.read_bytes())
        self.assertEqual(sha256(extracted.encode()).hexdigest(),
                         "03e7f1d93fc70953ff24a78819302f2574e32045ee1fcb325f990e81e0d65726")
        compile(extracted, "<frozen-real-SDXL-loader>", "exec")


if __name__ == "__main__":
    unittest.main()
