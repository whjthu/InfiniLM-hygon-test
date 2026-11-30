"""Feed realistic rank receipt files and replay the actual frozen contract locally."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import reduce as reduce_native

REPO = Path(__file__).resolve().parents[3]
SOURCE_BUNDLE = REPO / "local-only/vizwiz-three-updates-post-6073-rendered-v1"
STAMPS = ("a"*64, "b"*64, "c"*64, "d"*64)


def fixture(contract):
    physical = [f"{i % 12:064x}" for i in range(800)]
    logical = [list(range(rank, 96, 8)) for rank in range(8)]
    proof = dict(schema="gemma-vizwiz-native-arrow-occurrences-v2", view_SHA256=contract.VIEW,
                 exact_native_full_table_and_training_shuffle=True, logical_to_physical=list(reversed(range(800))),
                 physical_source_line_SHA256=physical, first12_logical_by_rank=logical)
    lineage = dict(view_SHA256=contract.VIEW, ordered_source_line_SHA256=physical)
    ranks = []
    for rank in range(8):
        items = {
            "owner.json": dict(PID=9500+rank, PGID=9499, rank=rank, local_rank=rank, startticks=7200+rank,
                               epoch=1796040000., deadline=1796041100.),
            "progress.json": dict(rank=rank, planned_updates=3, planned_microbatches=12, inputs=12,
                                  outputs=12, recorded_updates=3, saved_checkpoints=[]),
        }
        observed = []
        records = []
        for step in (1, 2, 3):
            moved = step > 1
            rates = [0.] if not moved else [0.0001]
            gradient = dict(present=476, absent=0, l2=.25, finite=True)
            before, after = (STAMPS[0], STAMPS[0]) if not moved else (STAMPS[step-2], STAMPS[step-1])
            delta = dict(parameter_tensors=476, changed_elements=20 if moved else 0,
                         changed_tensors=1 if moved else 0, l2=.1 if moved else 0., max_abs=.01 if moved else 0.)
            state = dict(global_step=step, counters=[float(step)]*476, learning_rates=rates, gradient=gradient,
                         delta=delta, parameters_before_SHA256=before, parameters_after_SHA256=after)
            items[f"optimizer-step-{step}-before.json"] = dict(global_step=step, learning_rates=rates,
                gradient=gradient, parameters_SHA256=before)
            items[f"optimizer-step-{step}-after.json"] = state
            records.append(dict(global_step=step, optimizer_slot_count=476, zero_learning_rate=not moved,
                                adapter_changed=moved, learning_rates=rates, adapter_before_SHA256=before,
                                adapter_after_SHA256=after, native_optimizer_step=deepcopy(state)))
            for offset in range((step-1)*4, step*4):
                slot = logical[rank][offset]
                index = proof["logical_to_physical"][slot]
                observed.append(dict(ordinal=offset+1, global_step=step-1, logical=slot, physical=index,
                    source_line_SHA256=physical[index], optimizer_learning_rates=rates, alignment_passed=True,
                    reference_targets_SHA256=STAMPS[3], effective_targets_SHA256=STAMPS[3], selector_mode="native_mask",
                    full_length=200, effective_length=10, supervised=9, selector_positions_SHA256=STAMPS[3],
                    full_collated_labels_SHA256=STAMPS[3], selected_forward_labels_SHA256=STAMPS[3],
                    full_text_and_bf16_image_SHA256=STAMPS[3], full_input={"SHA256": STAMPS[3]}))
        items["result.json"] = dict(rank=rank, world_size=8, completed_global_step=3, inputs=observed,
            outputs=[dict(ordinal=i+1, loss={"SHA256": STAMPS[3]}, loss_scalar=.25) for i in range(12)],
            steps=records, saved_checkpoints=[], nominal_scheduler_steps=25, actual_per_rank_microbatches=12,
            changing_steps_with_nonzero_rate=[2, 3], parameter_update_passed=True, expected_total_forward_occurrences=96)
        ranks.append(items)
    return proof, lineage, ranks


class Checks(unittest.TestCase):
    def setUp(self):
        self.contract = reduce_native.bundle(SOURCE_BUNDLE)
        self.proof, self.lineage, self.ranks = fixture(self.contract)

    def assess(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root).resolve()
            for rank, items in enumerate(self.ranks):
                directory = path / f"rank-{rank:02d}"
                directory.mkdir()
                for name, value in items.items():
                    (directory / name).write_bytes(reduce_native.wire(value))
            return reduce_native.reduce_ranks(self.contract, self.proof, self.lineage,
                lambda rank, name: reduce_native.load(path / f"rank-{rank:02d}" / name, 512 << 10))

    def test_all_8_96_and_two_positive_updates(self):
        ranks, metric, failure = self.assess()
        self.assertIsNone(failure)
        self.assertEqual(len(ranks), 8)
        self.assertEqual(metric["actual_forward_occurrences"], 96)
        self.assertEqual(metric["positive_parameter_changing_steps"], [2, 3])
        self.assertEqual(metric["optimizer_boundaries"], 3)

    def test_lr0_mutation_and_positive_no_update_preserve_after_record(self):
        for step, changes in ((1, 1), (2, 0)):
            with self.subTest(step=step):
                self.proof, self.lineage, self.ranks = fixture(self.contract)
                row = self.ranks[0][f"optimizer-step-{step}-after.json"]
                row["delta"]["changed_elements"] = changes
                ranks, metric, _ = self.assess()
                self.assertIsNone(metric)
                self.assertEqual(ranks[0]["status"], "invalid")
                self.assertTrue(ranks[0]["native_optimizer_observations"][step-1]["after_present"])
                self.assertFalse(ranks[0]["native_optimizer_observations"][step-1]["qualified"])

    def test_missing_rank_and_partial_return_denominator(self):
        self.ranks[0] = {}
        partial = self.ranks[1]
        partial.pop("result.json")
        partial.pop("optimizer-step-3-after.json")
        partial["progress.json"].update(outputs=8, inputs=8, recorded_updates=2)
        ranks, metrics, _ = self.assess()
        self.assertIsNone(metrics)
        self.assertEqual(len(ranks), 8)
        self.assertEqual([row["status"] for row in ranks[:2]], ["missing", "incomplete"])
        self.assertEqual(ranks[1]["forward_callback_progress"]["returned"], 8)
        self.assertFalse(ranks[1]["native_optimizer_observations"][2]["after_present"])

    def test_same_content_second_physical_slot_rejected(self):
        fixed = self.ranks[1]["result.json"]["inputs"][0]
        # Rank 5 already owns this second occurrence of the same source.
        duplicate = self.ranks[5]["result.json"]["inputs"][1]["physical"]
        self.assertNotEqual(fixed["physical"], duplicate)
        self.assertEqual(self.proof["physical_source_line_SHA256"][duplicate], fixed["source_line_SHA256"])
        fixed["physical"] = duplicate
        rank, metrics, error = self.assess()
        self.assertIsNone(metrics)
        self.assertEqual(rank[1]["status"], "complete_local")
        self.assertEqual(error["reason"], "EXACT_INDEPENDENT_NATIVE_FORWARD_AND_SLOT")

    def test_duplicate_rank_owners_and_parameter_consensus_rejected(self):
        self.ranks[3]["owner.json"]["PID"] = self.ranks[2]["owner.json"]["PID"]
        _, metrics, error = self.assess()
        self.assertIsNone(metrics)
        self.assertEqual(error["reason"], "EXACT_EIGHT_DISTINCT_RANK_OWNERS")


if __name__ == "__main__":
    unittest.main()
