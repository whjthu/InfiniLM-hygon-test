from copy import deepcopy
from pathlib import Path
import unittest

import bundle
import contract


def proof():
    physical = [str(i % 12) for i in range(800)]
    order = list(reversed(range(800)))
    return dict(schema="gemma-vizwiz-native-arrow-occurrences-v2", view_SHA256=contract.VIEW,
                exact_native_full_table_and_training_shuffle=True, logical_to_physical=order,
                physical_source_line_SHA256=physical,
                first12_logical_by_rank=[list(range(rank*12, rank*12+12)) for rank in range(8)]),         dict(view_SHA256=contract.VIEW, ordered_source_line_SHA256=physical)


def runs():
    return [dict(global_step=s, counters=[s]*476, learning_rates=[0 if s == 1 else .01],
                 gradient=dict(present=476, absent=0, finite=True, l2=1.0),
                 delta=dict(parameter_tensors=476, changed_elements=int(s > 1), changed_tensors=int(s > 1),
                            l2=float(s > 1), max_abs=float(s > 1))) for s in (1, 2, 3)]


class Tests(unittest.TestCase):
    def test_two_positive_changing_native_updates_and_first_zero(self):
        rows = runs()
        self.assertEqual(contract.final_updates(rows), [2, 3])
        for change in ("zero_lr", "no_movement", "counter", "nonfinite", "missing"):
            broken = deepcopy(rows)
            if change == "zero_lr":
                broken[2]["learning_rates"] = [0]
            elif change == "no_movement":
                broken[2]["delta"]["changed_elements"] = 0
            elif change == "counter":
                broken[2]["counters"][0] = 2
            elif change == "nonfinite":
                broken[1]["gradient"]["l2"] = float("inf")
            else:
                broken.pop()
            with self.subTest(change=change), self.assertRaises(ValueError):
                contract.final_updates(broken)

    def test_same_content_at_wrong_occurrence_rejected(self):
        document, lineage = proof()
        document["first12_logical_by_rank"][0][-1] = 100
        cursor = contract.Cursor(document, lineage, 0)
        self.assertEqual(list(cursor.watch([[0],[12]])), [[0],[12]])
        one = cursor.prepare("7")
        self.assertEqual(one["physical"], 799)
        cursor.forward(one)
        with self.assertRaisesRegex(ValueError, "EXACT_REAL_SAMPLER_SLOT"):
            cursor.prepare("7")
        document["first12_logical_by_rank"][1][0] = 0
        with self.assertRaisesRegex(ValueError, "EXACT_INDEPENDENT_NATIVE_ARROW"):
            contract.Cursor(document, lineage, 0)

    def test_independent_all_eight_ranks(self):
        document, lineage = proof()
        reports = []
        for rank, plan in enumerate(document["first12_logical_by_rank"]):
            rows = []
            for i, logical in enumerate(plan):
                slot = document["logical_to_physical"][logical]
                rows.append(dict(ordinal=i+1, global_step=i//4, logical=logical, physical=slot,
                                 source_line_SHA256=lineage["ordered_source_line_SHA256"][slot],
                                 alignment_passed=True))
            updates = runs()
            for row in updates:
                row.update(parameters_before_SHA256="a"*64, parameters_after_SHA256="b"*64)
            reports.append(dict(rank=rank, world_size=8, nominal_scheduler_steps=25, completed_global_step=3,
                                actual_per_rank_microbatches=12, inputs=rows, outputs=[dict(ordinal=i+1, loss_scalar=.125)
                                for i in range(12)], changing_steps_with_nonzero_rate=[2,3],
                                parameter_update_passed=True, saved_checkpoints=[],
                                steps=[{"native_optimizer_step": row} for row in updates]))
        self.assertEqual(contract.independent_ranks(reports, document, lineage)["actual_forward_occurrences"],96)
        reports[7]["inputs"][11]["physical"] = 900
        with self.assertRaisesRegex(ValueError, "EXACT_INDEPENDENT_NATIVE_FORWARD"):
            contract.independent_ranks(reports, document, lineage)

    def test_real_frozen_alignment_value_projection_and_off_by_one(self):
        files = bundle.render()
        a = { "__name__": "frozen" }
        exec(compile(files["vizwiz3_alignment.py"], "alignment", "exec"), a)
        full = [-100, -100, 11, 25, -100]
        desired = [-100, 11, 25]
        selectors = [False,True,True,False,True]
        p = a["positions"](selectors, len(full))
        self.assertTrue(a["alignment"](full, desired, p, mode="native_mask")["alignment_passed"])
        self.assertTrue(a["shifted_one_is_rejected"](full, desired, p, mode="native_mask"))
        with self.assertRaisesRegex(ValueError, "PROJECTED_CAUSAL_LABEL_IDENTITY"):
            a["alignment"](full, [-100, 25, 11], p, mode="native_mask")
        self.assertNotIn(b"bool(changing_steps)", files["gemma_vizwiz_three_updates.py"])
        self.assertIn(b"UPDATES = 3", files["gemma_vizwiz_three_updates.py"])


if __name__ == "__main__":
    unittest.main()
