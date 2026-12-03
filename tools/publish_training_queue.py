#!/usr/bin/env python3
"""Publish the training planner's queue for the Model Playground board."""

import argparse
import json
import os
import re
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def export(plan, submissions):
    observed_at = datetime.fromisoformat(submissions["observed_at"])
    if observed_at.utcoffset() is None:
        raise ValueError("Scheduler observation requires an explicit timezone")
    entries = []
    seen = set()
    native_seen = set()
    for row in plan["entries"]:
        entry = dict(row)
        key = entry["id"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", key) or key in seen:
            raise ValueError(f"Invalid or duplicate queue ID: {key}")
        seen.add(key)
        if entry["state"] not in {"planned", "blocked"} or "workload_id" in entry:
            raise ValueError(f"Submission identity must come from the scheduler observation: {key}")
        native = submissions["entries"].get(key, {})
        step = native.get("step")
        state = native.get("state")
        if step is not None:
            if not re.fullmatch(r"[0-9]+\.[0-9]+", step) or step in native_seen:
                raise ValueError(f"Invalid or duplicate Slurm step: {step}")
            native_seen.add(step)
            if state == "RUNNING" or state in {
                "COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "NODE_FAIL",
                "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED",
            }:
                continue
            entry.update(state="submitted", workload_id=step)
        entries.append(entry)
    return {"schema": "model-playground.training-queue/v1", "instance_id": plan["instance_id"],
            "observed_at": observed_at.isoformat(), "entries": entries}


def publish(path, snapshot):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(snapshot, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def stock(queue, observed_at, owned_cards, configured_target=0):
    """Count executable stock across all batches in the queue, at one observation time."""
    queue_stamp = datetime.fromisoformat(queue["observed_at"])
    if (queue.get("schema") != "model-playground.training-queue/v1"
            or queue_stamp.utcoffset() is None or observed_at.utcoffset() is None or queue_stamp > observed_at
            or type(owned_cards) is not int or owned_cards < 0
            or type(configured_target) is not int or configured_target < 0):
        raise ValueError("Invalid training queue observation or capacity")
    target = max(owned_cards * 3, configured_target)
    counts, cards = Counter(), Counter()
    seen, counted_evidence = set(), set()
    eligible, excluded = [], {}
    ready_to_start_cards = 0
    eligible_without_placement = []
    for entry in queue["entries"]:
        key = entry["id"]
        if key in seen:
            raise ValueError(f"Duplicate stable training queue ID: {key}")
        seen.add(key)
        state = entry["state"]
        counts[state] += 1
        ready_cards = entry.get("requested_cards")
        if entry.get("kind") != "training" or type(ready_cards) is not int or ready_cards <= 0:
            continue
        if state not in {"ready", "approved_waiting"}:
            continue
        proof = entry.get("readiness", {})
        raw_pins = tuple(proof.get(field, "") for field in
                         ("inputs_sha256", "recipe_sha256", "pilot_sha256", "approval_sha256"))
        if (not all(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) for value in raw_pins)
                or not isinstance(proof.get("evidence"), str) or not proof["evidence"]
                or entry.get("workload_id") or entry.get("acceptance")):
            excluded[key] = "incomplete_or_already_handed_off"
            continue
        try:
            evidence_stamp = datetime.fromisoformat(entry["observed_at"])
            expires = datetime.fromisoformat(proof["valid_until"])
            if not evidence_stamp <= observed_at < expires:
                raise ValueError("Observation or validity interval is out of range")
        except (KeyError, TypeError, ValueError):
            excluded[key] = "expired_or_invalid_observation"
            continue
        if state == "ready":
            identity = raw_pins[:2]
            if identity in counted_evidence:
                excluded[key] = "duplicate_input_and_recipe"
                continue
            counted_evidence.add(identity)
            eligible.append(key)
            if entry.get("scheduler_ready") is True:
                ready_to_start_cards += ready_cards
            elif type(entry.get("scheduler_ready")) is not bool:
                eligible_without_placement.append(key)
        cards[state] += ready_cards
    return dict(schema="infiniops.training-ready-inventory/v1", instance_id=queue["instance_id"],
                observed_at=observed_at.astimezone(timezone.utc).isoformat(),
                queue_observed_at=queue_stamp.astimezone(timezone.utc).isoformat(),
                owned_cards=owned_cards, target_ready_cards=target, ready_cards=cards["ready"],
                ready_card_deficit=max(0, target-cards["ready"]), ready_training_ids=sorted(eligible),
                ready_to_start_cards_lower_bound=ready_to_start_cards,
                ready_without_current_placement=sorted(eligible_without_placement),
                approved_waiting_cards=cards["approved_waiting"], queue_state_counts=dict(counts),
                excluded=excluded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("submissions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    submissions = json.loads(args.submissions.read_bytes())
    publish(args.output, export(plan, submissions))


if __name__ == "__main__":
    main()
