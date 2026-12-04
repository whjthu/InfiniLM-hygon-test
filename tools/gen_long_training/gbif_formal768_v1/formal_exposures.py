"""Verify the complete durable GBIF three-image optimizer input ledger."""

from collections import Counter
from hashlib import sha256
import json

from continuous_sft_batches import index_digest
from scope import triplet_key


ROWS, WORLD, ACCUMULATION, UPDATES = 4808, 8, 4, 768
BATCH = WORLD * ACCUMULATION
TRAIN_SHA = "078a4e8f16463a8ad307d3fcb97daa7d98b1b2a11d5ecb6f66230d727247e454"
NATIVE_EPOCH_COUNTS = [601] * 5 + [67]


def image_paths(row):
    return [image["path"] if isinstance(image, dict) else image for image in row["images"]]


def key(row):
    return triplet_key(image_paths(row)).hexdigest()


def audit_exposures(run, train, sampler):
    rows = [json.loads(line) for line in train.read_bytes().splitlines()]
    approved = {}
    for row in rows:
        reference, first, second = image_paths(row)
        original = triplet_key([reference, first, second]).hexdigest()
        reversed_candidates = triplet_key([reference, second, first]).hexdigest()
        approved[original] = min(original, reversed_candidates)
    if len(approved) != ROWS:
        raise ValueError("Ambiguous original ordered triplet identities")
    rank_records, order_pins = [], {}
    for rank in range(WORLD):
        path = run / f"formal-exposures-rank{rank}.jsonl"
        raw = path.read_bytes()
        records = [json.loads(line) for line in raw.splitlines()]
        if [x["update"] for x in records] != list(range(1, UPDATES + 1)):
            raise ValueError("Each distinct rank must record every completed update")
        if any(len(x["indices"]) != ACCUMULATION or len(x["triplets"]) != ACCUMULATION for x in records):
            raise ValueError("One actual optimizer input window has incomplete rank inputs")
        if index_digest(i for x in records for i in x["indices"]) != sampler["rank_order_sha256"][rank]:
            raise ValueError("Durable minibatch indices do not match the native rank sampler")
        order_pins[path.name] = sha256(raw).hexdigest()
        rank_records.append(records)
    total = Counter()
    unordered = Counter()
    for group in zip(*rank_records, strict=True):
        keys = [token for event in group for token in event["triplets"]]
        if len(keys) != BATCH:
            raise ValueError("A globally completed update is not exactly 32 supervised triplets")
        total.update(keys)
        unordered.update(approved[token] for token in keys)
    if set(total) != set(approved) or sum(total.values()) != UPDATES * BATCH:
        raise ValueError("The formal optimized population or measured total exposure differs from the contract")
    return {"actual_updates": UPDATES, "global_batch": BATCH, "ordered_triplet_presentations": sum(total.values()),
            "unique_ordered_triplets": len(total), "repeated_ordered_triplet_presentations": sum(total.values())-len(total),
            "unique_unordered_triplets": len(unordered),
            "repeated_unordered_triplet_presentations": sum(unordered.values())-len(unordered),
            "actual_image_slots": 3*sum(total.values()), "rank_trace_sha256": order_pins,
            "native_sampler_order_sha256": sampler["global_order_sha256"]}


