"""Validate real VizWiz physical occurrences and exact optimizer boundaries."""
from hashlib import sha256
import json
import math


VIEW = "cebeecad13db010a06f2ae7ef48260c6b26cc5ad42ea4993f6b8a60849ce1ad4"
SHARD = "ad05502b587d37eb4de7d7cd61f5f652eb7751403320f2b18524d21b7fbd340c"
LOADER = "cb8d82b0de999f21349b7dd261d30919fcf692f0b1d7504ca2594e88e8fd0e96"
SWIFT = "/swift-runtime/site/swift"
MIXIN = "6b6de2e7503ce414cb837961e1355be41a56787ecca502e8570bfcfa36c15ab9"
SEQ = "28fe9cb927390ad423add8b98411a90fb2d1c801ead124b354802bdd0779ecf6"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def pin(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(raw).hexdigest()


def physical_proof(proof, lineage, rank):
    order = proof["logical_to_physical"]
    physical = lineage["ordered_source_line_SHA256"]
    plan = proof["first12_logical_by_rank"]
    need(proof["schema"] == "gemma-vizwiz-native-arrow-occurrences-v2"
         and proof["view_SHA256"] == lineage["view_SHA256"] == VIEW
         and proof["exact_native_full_table_and_training_shuffle"] is True
         and len(physical) == len(order) == 800 and sorted(order) == list(range(800))
         and all(type(item) is int for item in order)
         and proof["physical_source_line_SHA256"] == physical
         and len(plan) == 8 and all(len(row) == 12 for row in plan)
         and len(set(i for row in plan for i in row)) == 96
         and all(type(i) is int and 0 <= i < 800 for row in plan for i in row)
         and type(rank) is int and 0 <= rank < 8, "EXACT_INDEPENDENT_NATIVE_ARROW_800_AND_96_FIRST_OCCURRENCES")
    return order, physical, plan[rank]


class Cursor:
    def __init__(self, proof, lineage, rank):
        self.order, self.physical, self.plan = physical_proof(proof, lineage, rank)
        self.emitted = []
        self.consumed = 0

    def watch(self, batches):
        for batch in batches:
            need(type(batch) is list and len(batch) == 1 and type(batch[0]) is int
                 and 0 <= batch[0] < 800 and len(self.emitted) < 100, "EXACT_REAL_NATIVE_SAMPLER_INDEX")
            self.emitted.append(batch[0])
            yield batch

    def prepare(self, source_line):
        i = self.consumed
        need(i < 12 and i < len(self.emitted) and self.emitted[i] == self.plan[i],
             "EXACT_REAL_SAMPLER_SLOT_IN_PREPARED_ORDER")
        logical = self.emitted[i]
        physical = self.order[logical]
        need(self.physical[physical] == source_line, "EXACT_LIVE_COLLATOR_CONTENT_FOR_PHYSICAL_OCCURRENCE")
        return {"logical": logical, "physical": physical, "source_line_SHA256": source_line}

    def forward(self, record):
        need(record == self.prepare(record["source_line_SHA256"]), "EXACT_PREPARED_FORWARD_SLOT")
        self.consumed += 1


def qualify_step(step, counters, lr, gradient, delta):
    need(type(step) is int and step in (1, 2, 3) and len(counters) == 476
         and all(value == step for value in counters)
         and lr and all(math.isfinite(value) and (value == 0 if step == 1 else value > 0) for value in lr),
         "THREE_ACTUAL_NATIVE_ADAMW_BOUNDARIES_ZERO_POSITIVE_POSITIVE")
    need(gradient["present"] > 0 and gradient["present"] + gradient["absent"] == 476
         and gradient["finite"] is True and math.isfinite(gradient["l2"]) and gradient["l2"] > 0,
         "ACTUAL_FINITE_NONZERO_STEP_GRADIENT")
    moved = step in (2, 3)
    need(delta["parameter_tensors"] == 476
         and all((value > 0 if moved else value == 0) for value in
                 (delta["changed_elements"], delta["changed_tensors"], delta["l2"], delta["max_abs"]))
         and math.isfinite(delta["l2"]) and math.isfinite(delta["max_abs"]),
         "TWO_DISTINCT_POSITIVE_PARAMETER_CHANGES")


def final_updates(steps):
    need([entry["global_step"] for entry in steps] == [1, 2, 3],
         "EXACT_THREE_ORDERED_NATIVE_OPTIMIZER_STEPS")
    for entry in steps:
        qualify_step(entry["global_step"], entry["counters"], entry["learning_rates"],
                     entry["gradient"], entry["delta"])
    positives = [entry["global_step"] for entry in steps if all(lr > 0 for lr in entry["learning_rates"])
                 and entry["delta"]["changed_elements"] > 0]
    need(positives == [2, 3], "EXACT_TWO_POSITIVE_LR_PARAMETER_CHANGING_STEPS")
    return positives


def independent_ranks(reports, proof, lineage):
    need(len(reports) == 8 and [row["rank"] for row in reports] == list(range(8)),
         "EXACT_INDEPENDENT_EIGHT_RANK_DENOMINATOR")
    normalized = []
    all_slots = []
    for row in reports:
        rank = row["rank"]
        order, physical, expected = physical_proof(proof, lineage, rank)
        need(row["world_size"] == 8 and row["nominal_scheduler_steps"] == 25
             and row["completed_global_step"] == 3 and row["actual_per_rank_microbatches"] == 12
             and len(row["inputs"]) == len(row["outputs"]) == 12
             and row["changing_steps_with_nonzero_rate"] == [2, 3]
             and row["parameter_update_passed"] is True
             and not row["saved_checkpoints"], "EXACT_COMPLETED_RANK_THREE_UPDATE_WINDOW")
        actual = [record["native_optimizer_step"] for record in row["steps"]]
        final_updates(actual)
        normalized.append(actual)
        for offset, (source, result) in enumerate(zip(row["inputs"], row["outputs"], strict=True)):
            logical = expected[offset]
            slot = order[logical]
            need(source["ordinal"] == result["ordinal"] == offset + 1 and source["global_step"] == offset // 4
                 and source["logical"] == logical and source["physical"] == slot
                 and source["source_line_SHA256"] == physical[slot]
                 and source["alignment_passed"] is True and math.isfinite(result["loss_scalar"]),
                 "EXACT_INDEPENDENT_NATIVE_FORWARD_AND_SLOT")
            all_slots.append(slot)
    need(len(set(all_slots)) == 96, "NO_DUPLICATE_PHYSICAL_SLOTS_ACROSS_LIVE_RANKS")
    for steps in normalized[1:]:
        need(all(all(x[key] == y[key] for key in
                     ("global_step", "counters", "learning_rates", "parameters_before_SHA256", "parameters_after_SHA256"))
                 for x, y in zip(normalized[0], steps, strict=True)),
             "EXACT_RANK_AGREEMENT_NATIVE_STEPS_AND_PARAMETERS")
    return {"rank_count": 8, "actual_forward_occurrences": 96, "optimizer_boundaries": 3,
            "positive_parameter_changing_steps": [2, 3], "physical_occurrences_SHA256": pin(all_slots)}
