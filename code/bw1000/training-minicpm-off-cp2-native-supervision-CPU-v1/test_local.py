"""Portable fixture for exact prefix, all failures, and causal mask coordinates."""
import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import render


class Boundaries(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, raw in render.files().items():
            (Path(tmp.name) / name).write_bytes(raw)
            self.addCleanup(sys.modules.pop, name.removesuffix(".py"), None)
        sys.path.insert(0, tmp.name)
        self.addCleanup(sys.path.remove, tmp.name)
        self.probe = importlib.import_module("probe")

    def test_format_and_shift_fingerprints(self):
        p = self.probe
        inputs = list(range(7))
        full = [-100, -100, 12, -100, 12, -100, 15]
        before = {"labels": full, "input_ids": inputs}
        native = {"labels": [-100, 12, 12, 15], "input_ids": inputs,
                  "logits_to_keep": [False, True, False, True, False, True, True]}
        result = p.observed_prepared(native, before)
        self.assertEqual(result["shifted_supervised"], 3)
        self.assertEqual(result["original_coordinate_positions_SHA256"], p.mask(full)["effective_positions_SHA256"])
        self.assertTrue(result["causal_targets_preserved"])
        native["logits_to_keep"] = [False, False, True, False, True, True, True]
        wrong = p.observed_prepared(native, before)
        self.assertFalse(wrong["original_positions_preserved"])
        self.assertFalse(wrong["causal_targets_preserved"])
        native["logits_to_keep"] = [False, False, True]
        with self.assertRaisesRegex(ValueError, "SELECTOR_EXTENT"):
            p.observed_prepared(native, before)

    def test_counts_separate_old_cpu_gpu_and_missing(self):
        p = self.probe
        old = {"length": 261, "shifted_supervised": 6}
        cpu = {"length": 261, "shifted_supervised": 10}
        ledger = {(0, 1): {"historic_GPU": old, "historic_CPU6": cpu,
                          "encode": {"input_length": 261, "shifted_supervised": 10},
                          "collate": {"input_length": 261, "shifted_supervised": 6}},
                  (0, 2): {"state": "missing"}}
        actual = p.counts(ledger)
        self.assertEqual(actual["encode"]["CPU_has_four_more_supervised"], 1)
        self.assertEqual(actual["encode"]["original_4479_count_pair_equal"], 1)
        self.assertEqual(actual["collate"]["historic_count_pair_equal"], 1)
        self.assertEqual(actual["trainer"]["observed"], 0)
        self.assertTrue(all(v["planned"] == 64 for v in actual.values()))

    def test_exact_prefix_repeats_source_but_not_physical_slot(self):
        p = self.probe
        mapping = list(reversed(range(800)))
        typed = [str(i) for i in range(800)]
        sha = p.order.digest(p.order.wire(mapping))
        prior = []
        for rank in range(8):
            slots = []
            for logical in range(rank, rank + 8*8, 8):
                physical = mapping[logical]
                slots.append({"logical": logical, "physical": physical, "source_ordinal": physical % 6 + 1,
                              "typed_SHA256": typed[physical]})
            prior.append({"order_SHA256": sha, "slots": slots})
        self.assertEqual(len(p.prefix(prior, mapping, typed)), 64)
        prior[0]["slots"][0]["typed_SHA256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "ARROW_OCCURRENCE"):
            p.prefix(prior, mapping, typed)


if __name__ == "__main__":
    main()
