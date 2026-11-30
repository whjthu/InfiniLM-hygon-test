"""Regressions for the local historical boundary consumer."""
from copy import deepcopy
import json
import unittest

import freeze


class Boundary(unittest.TestCase):
    def test_actual_receipts_and_source_match(self):
        value = freeze.freeze(freeze.REPO)
        self.assertEqual(value["arms"], {"continuous": "1087656.1139", "restored_cp10": "1103606.3650"})
        self.assertEqual([row["step"] for row in value["readback_steps"]], [16, 17])
        self.assertEqual(value["readback_steps"][0]["loss_absolute_difference"], 0)
        self.assertGreater(value["readback_steps"][1]["loss_absolute_difference"], 1e-6)
        self.assertIsNone(value["state_at_after_16_before_17"])
        self.assertFalse(value["CP20_named_value_match_flags"]["optimizer_SHA256"])

    def test_wrong_timeline_drift_tamper_and_order(self):
        rel, checksum, bound = freeze.REFERENCE["public_scalar"]
        rows = json.loads(freeze.read_exact(freeze.REPO / rel, bound, checksum))["result"]["per_step"]
        altered = deepcopy(rows)
        altered[0], altered[1] = altered[1], altered[0]
        with self.assertRaisesRegex(ValueError, "ORDINALS"):
            freeze.step_window(altered)
        altered = deepcopy(rows)
        altered[5]["loss_absolute_difference"] = 0.1
        with self.assertRaisesRegex(ValueError, "ARITHMETIC"):
            freeze.step_window(altered)
        altered = deepcopy(rows)
        altered[5]["resumed_loss"] += 0.1
        altered[5]["loss_absolute_difference"] = abs(altered[5]["continuous_loss"] - altered[5]["resumed_loss"])
        with self.assertRaisesRegex(ValueError, "DRIFT_AT_GLOBAL_STEP17"):
            freeze.step_window(altered)

    def test_original_lr_and_nominal_schedule_bind(self):
        rel, checksum, bound = freeze.REFERENCE["v2_loop"]
        raw = freeze.read_exact(freeze.REPO / rel, bound, checksum)
        with self.assertRaisesRegex(ValueError, "25_STEP_CONTRACT"):
            freeze.source_recipe(raw.replace(b"lr=1e-4", b"lr=0"))
        with self.assertRaisesRegex(ValueError, "PINNED_ORIGINAL_BYTES"):
            freeze.read_exact(freeze.REPO / rel, bound, "0" * 64)


if __name__ == "__main__":
    unittest.main()
