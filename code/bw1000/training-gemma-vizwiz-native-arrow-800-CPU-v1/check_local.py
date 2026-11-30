"""Exercise provenance and full-denominator rejection without native providers."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import render

with tempfile.TemporaryDirectory() as scratch:
    root = Path(scratch)
    output = root / "one"
    receipt = render.render(output)
    assert receipt == render.render(root / "two")
    sys.path.insert(0, str(output))
    spec = importlib.util.spec_from_file_location("vizwiz_probe", output / "probe.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    sys.path.pop(0)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training-gemma-vizwiz-three-updates-native-v2"))
from contract import physical_proof
sys.path.pop(0)


class Checks(unittest.TestCase):
    def setUp(self):
        sources = [probe.lineage.encode({"images": [f"/training/image{i}.png"],
                                         "messages": [{"role": "user", "content": f"question{i}"},
                                                      {"role": "assistant", "content": f"answer{i}"}]})
                   for i in range(12)]
        self.raw = b"".join(sources[i % 12] for i in range(800))
        self.values, self.hashes = probe.view_rows(self.raw, probe.lineage.digest(self.raw), len(self.raw))
        self.order = list(reversed(range(800)))
        self.logical = [list(range(rank, 800, 8)) for rank in range(8)]
        self.typed = [probe.lineage.digest(probe.lineage.encode(self.values[i][0])) for i in range(800)]
        self.ranks = [{"rank": rank, "order": self.order.copy(), "typed": self.typed.copy(),
                       "observed": [{"logical": index, "physical": self.order[index],
                                     "typed_row_SHA256": self.typed[self.order[index]]} for index in indexes]}
                      for rank, indexes in enumerate(self.logical)]

    def check(self, reports):
        return probe.assemble(reports, self.logical, self.values, self.hashes)

    def test_consumer_accepts_full_evidence_shape(self):
        out = self.check(self.ranks)
        lineage = {"ordered_source_line_SHA256": self.hashes, "view_SHA256": probe.VIEW_SHA}
        for rank in range(8):
            result = physical_proof(out, lineage, rank)
            self.assertEqual(result[2], self.logical[rank][:12])
        self.assertEqual(out["verified_physical"], 800)

    def test_missing_or_duplicate_rank_rejected(self):
        with self.assertRaisesRegex(ValueError, "EIGHT_RANK"):
            self.check(self.ranks[:-1])
        wrong = deepcopy(self.ranks)
        wrong[7]["rank"] = 6
        with self.assertRaisesRegex(ValueError, "OWNER"):
            self.check(wrong)

    def test_identical_content_does_not_mask_occurrence_swap(self):
        wrong = deepcopy(self.ranks)
        current = wrong[0]["observed"][0]
        physical = current["physical"]
        self.assertEqual(current["typed_row_SHA256"], self.typed[physical - 12])
        current["physical"] -= 12
        with self.assertRaisesRegex(ValueError, "OCCURRENCE"):
            self.check(wrong)

    def test_native_projection_disagreement_rejected(self):
        wrong = deepcopy(self.ranks)
        wrong[2]["order"][0], wrong[2]["order"][12] = wrong[2]["order"][12], wrong[2]["order"][0]
        with self.assertRaisesRegex(ValueError, "CONSENSUS"):
            self.check(wrong)

    def test_wrong_order_even_with_self_digest_is_rejected(self):
        lines = self.raw.splitlines(keepends=True)
        lines[0], lines[1] = lines[1], lines[0]
        wrong = b"".join(lines)
        with self.assertRaisesRegex(ValueError, "ROSTER"):
            probe.view_rows(wrong, probe.lineage.digest(wrong), len(wrong))
        with self.assertRaisesRegex(ValueError, "VIEW_BYTES"):
            probe.view_rows(wrong, probe.lineage.digest(self.raw), len(wrong))


if __name__ == "__main__":
    unittest.main()
