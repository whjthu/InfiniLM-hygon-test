"""Offline regression for the actual frozen native source and the target coordinate."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render


class Row:
    def __init__(self, ids):
        self.ids = ids
        self.shape = (1, len(ids))

    def __getitem__(self, index):
        if index == 0:
            return self
        raise IndexError(index)

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.ids


class Scores:
    shape = (1, 151936)

    def __init__(self, star=None):
        self.star = star

    def __getitem__(self, _):
        return self

    def __setitem__(self, entry, value):
        if entry[0] == 0 and value == 0:
            self.star = entry[1]

    def argmax(self):
        return SimpleNamespace(item=lambda: self.star)


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = render.worker()
        cls.ns = {"__name__": "eos_local_checks"}
        exec(compile(cls.body, "<frozen same-prefix worker>", "exec"), cls.ns)

    def test_actual_native_derive_rechecks_roster_before_model_load(self):
        native = render.HERE.parent / "training-llava-clevr-original5000-val16-native-v4/native.py"
        derived = self.ns["derive"](native.read_bytes())
        self.assertLess(derived.index("_verify_inputs(args, probe)"), derived.index('current["phase"] = "load_base"'))
        self.assertIn("ACTUAL_RUNTIME_VERSIONS", derived)
        self.assertIn("INPUT_WEIGHT_FILE_CHANGED_DURING_PAIRED_RUN", derived)
        self.assertIn(b"planned=2", self.body)

    def test_fixed_unique_exposed_image_gate(self):
        row = ("row", {"sha256": self.ns["IMAGE_SHA"], "bytes": self.ns["IMAGE_BYTES"]}, "suffix")
        self.assertIs(self.ns["frozen_row"]([row]), row)
        for rows in ([], [row, row], [("row", {"sha256": self.ns["IMAGE_SHA"], "bytes": 1}, "suffix")]):
            with self.assertRaisesRegex(ValueError, "EXACT_ONE_5798_IMAGE"):
                self.ns["frozen_row"](rows)

    def test_only_caption_is_forced_and_target_scores_are_unchanged(self):
        trace = self.ns["ForcedCaption"]([1, 2], [3, 4], SimpleNamespace(full_like=lambda *_: Scores()))
        raw = Scores(19)
        self.assertEqual(trace(Row([1, 2]), raw).star, 3)
        with self.assertRaisesRegex(ValueError, "EXACT_REAL_INCREMENTAL"):
            trace(Row([1, 2, 99]), raw)
        self.assertEqual(trace(Row([1, 2, 3]), raw).star, 4)
        self.assertIs(trace(Row([1, 2, 3, 4]), raw), raw)
        self.assertEqual(trace.target_selected, 19)
        with self.assertRaisesRegex(ValueError, "EXACT_REAL_INCREMENTAL"):
            trace(Row([1, 2, 3, 4, 19]), raw)


if __name__ == "__main__":
    unittest.main()
