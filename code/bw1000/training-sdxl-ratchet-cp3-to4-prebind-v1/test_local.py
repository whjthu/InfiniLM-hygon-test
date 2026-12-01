"""Verify pinned source extraction and strict native batch admission offline."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import entry
import prebind


LOCAL = Path(__file__).resolve().parents[3] / "local-only"
TRAINER = LOCAL / ("training-sdxl-style18-public-candidate-cli-v1-original/candidate-source-root/"
                   "examples/text_to_image/train_text_to_image_lora_sdxl.py")
READBACK = LOCAL / "sdxl-cp3-reserve-bounded-checkpoint-and-provider-5bc350e75d634c639bc8eb17ce1a80f0.json"
SCOPE = "1" * 32
PROBE = "2" * 32


def pins(value):
    return {name: dict(bytes=size, SHA256=digest) for name, (size, digest) in value.items()}


def fixture():
    row = ["1194900.6390", "sdxl-ratchet-cp4-prebind-" + PROBE[:12], "COMPLETED", "0:0", "10",
           "f13r3n03", "cpu=2,mem=16G,node=1", "2026-12-01T01:00:00", "2026-12-01T01:00:10"]
    matched = dict(role="view-02-rgb.png", legal="focused-identity-only")
    probe = dict(scope=SCOPE, prior_CP3_request=prebind.ORIGINAL, prior_result_SHA256=prebind.CP3_RESULT,
                 probe_request=PROBE, actual_zero_GRES_step=row[0], prior_CP3_members=pins(prebind.CP3_PINS),
                 provider_files=pins(prebind.PROVIDERS), logical_epoch=1, skipped_batches=0, index_in_loader=0,
                 workers=2, saved_accelerator_step=0, nominal_steps=25, device_RNG_applied=False,
                 uninterrupted_metadata_first_epoch=prebind.PAST_ROLES, actual_optimizer_updates=0,
                 resumed_first=matched, uninterrupted_metadata_first=matched.copy(), input_drift=False)
    return dict(probe=probe, accounting=row, probe_SHA256="a" * 64)


class TestRatchetPrebind(unittest.TestCase):
    def test_actual_cp3_and_provider_pins(self):
        raw = READBACK.read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), "9cbc3b260a28a0d487e340c4bcc760f5b13aaba73b5665a41e38fc04d14f1784")
        response = json.loads(raw)["response"]
        self.assertEqual(response["checkpoint_members"], pins(prebind.CP3_PINS))
        self.assertEqual(response["image_accelerate_member_pins"], pins(prebind.PROVIDERS))

    def test_actual_original_ratchet_input_helper_pin(self):
        path = LOCAL.parent / "code/bw1000/training-sdxl-ratchet-native-first-update-v1/ratchet_input.py"
        self.assertEqual(sha256(path.read_bytes()).hexdigest(), prebind.INPUT_HELPER_SHA)

    def test_actual_stock_trainer_has_native_slice_and_no_models(self):
        raw = TRAINER.read_bytes()
        direct = prebind.extract(raw)
        parsed = ast.parse(direct)
        self.assertEqual([node.name for node in parsed.body], ["tokenize_prompt", "make"])
        self.assertEqual(sha256(direct.encode()).hexdigest(),
                         "03e7f1d93fc70953ff24a78819302f2574e32045ee1fcb325f990e81e0d65726")
        self.assertIn("genmlu_generator = torch.Generator().manual_seed(args.seed)", direct)
        self.assertIn("num_workers=args.dataloader_num_workers", direct)
        with self.assertRaisesRegex(ValueError, "EXACT_STOCK_3597"):
            prebind.extract(raw + b" ")
        self.assertEqual(prebind.fresh_epoch(3, 3, 1), (1, 0))
        with self.assertRaisesRegex(ValueError, "EXACT_CROSS_THREE_VIEW"):
            prebind.fresh_epoch(3, 2, 1)

    def test_no_mismatched_live_input_drift_or_wrong_terminal(self):
        wrapper = fixture()
        actual = entry.authority(wrapper, "a" * 64, SCOPE)
        with patch.object(entry, "project", return_value=actual):
            self.assertEqual(entry.first_batch(actual, 3, 1, 1, 0, 0, None, None, None, None, None), actual)
            with self.assertRaisesRegex(ValueError, "EXACT_PRODUCTION_CP3"):
                entry.first_batch(actual, 3, 0, 0, 0, 0, None, None, None, None, None)
        with patch.object(entry, "project", return_value={"role": "new"}):
            with self.assertRaisesRegex(ValueError, "EXACT_GPU_FIRST_EXPOSURE"):
                entry.first_batch(actual, 3, 1, 1, 0, 0, None, None, None, None, None)
        wrapper["probe"]["uninterrupted_metadata_first"]["role"] = "different"
        wrapper["probe"]["input_drift"] = True
        with self.assertRaisesRegex(ValueError, "CP4_CONTINUITY_REQUIRES"):
            entry.authority(wrapper, "a" * 64, SCOPE)
        wrapper["accounting"][6] += ",gres/dcu=1"
        with self.assertRaisesRegex(ValueError, "EXACT_INDEPENDENT_PREBIND"):
            entry.authority(wrapper, "a" * 64, SCOPE)


if __name__ == "__main__":
    unittest.main()
