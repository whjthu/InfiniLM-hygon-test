#!/usr/bin/env python3
"""Publish the training planner's queue for the Model Playground board."""

import argparse
import json
import os
import re
import tempfile
from datetime import datetime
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
