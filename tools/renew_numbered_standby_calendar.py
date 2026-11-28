"""Read a pinned standby calendar and turn over one exact group of predecessors."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re


HEX32 = re.compile("[0-9a-f]{32}")
HEX40 = re.compile("[0-9a-f]{40}")
HEX64 = re.compile("[0-9a-f]{64}")
PARENTS = {"1103606", "1194900"}
BASE = "6506e772e729621187c9ad9838fe797f369a696320ec2d177eabbc4a9c5220af"


def exact(path, expected, limit):
    if path.resolve(strict=True) != path.absolute() or not path.is_file() or not HEX64.fullmatch(expected):
        raise ValueError("Expected a regular source with a pinned SHA256")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if not 0 < len(raw) <= limit or sha256(raw).hexdigest() != expected:
        raise ValueError("Calendar source or evidence differs")
    return raw


def validate(calendar):
    if set(calendar["groups"]) != {entry["original_group"] for batch in calendar["batches"]
                                    for entry in batch["predecessors"]}:
        raise ValueError("Historical receipt coverage differs")
    if calendar["active_termination"] or not calendar["standby_only"]:
        raise ValueError("A calendar cannot stop an active worker")
    seen_steps, seen_nodes, seen_reqs = set(), set(), set()
    for index, batch in enumerate(calendar["batches"]):
        req, parent = batch["request"], batch["parent"]
        entries = batch["predecessors"]
        if (batch["index"] != index or parent not in PARENTS or not HEX32.fullmatch(req)
                or req in calendar["groups"] or req in seen_reqs or not 1 <= len(entries) <= 8):
            raise ValueError("Calendar batch conflicts with another scope")
        seen_reqs.add(req)
        for entry in entries:
            name, step = entry["node"], entry["step"]
            group = entry["original_group"]
            history = calendar["groups"][group]
            label = f"training80-dcu-standby-{group[:12]}-{name}"
            if ((parent, group) != (history["parent"], history["request"])
                    or not HEX32.fullmatch(group) or not HEX64.fullmatch(history["original_receipt_SHA256"])
                    or name in seen_nodes or step in seen_steps or not re.fullmatch(r"f\d\dr\d+n\d\d", name)
                    or not re.fullmatch(parent + r"\.\d+", step) or entry["label"] != label
                    or type(entry["budget_seconds"]) is not int or not 0 < entry["budget_seconds"] <= 10800
                    or type(entry["probable_end"]) is not int
                    or any(not HEX64.fullmatch(entry[n]) for n in ("expected_SHA256", "worker_SHA256"))):
                raise ValueError("Invalid predecessor identity, budget or attribution")
            seen_nodes.add(name)
            seen_steps.add(step)
    if len(seen_steps) != calendar["rows"]:
        raise ValueError("Calendar population differs from the observed scope")


def run(calendar, index, publication, adapter, base, check_only=False):
    validate(calendar)
    if not HEX40.fullmatch(publication) or not 0 <= index < len(calendar["batches"]):
        raise ValueError("A published calendar and indexed batch are required")
    batch = calendar["batches"][index]
    parent, request = batch["parent"], batch["request"]
    entries = batch["predecessors"]
    os.environ.update(TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="standard")
    terminals, pending = {}, []
    for group in sorted({entry["original_group"] for entry in entries}):
        subset = {"parent": parent, "predecessors": [entry for entry in entries if entry["original_group"] == group]}
        confirmed, waiting = adapter["confirm_predecessors"](subset, calendar["groups"][group], base["query"])
        terminals.update(confirmed)
        pending.extend(waiting)
    result = {"request": request, "calendar_batch": index, "terminals": terminals,
              "pending": pending, "launch_attempted": False, "synthetic": True}
    if not pending and not check_only:
        source = json.dumps(terminals, sort_keys=True, allow_nan=False).encode()
        scope = {"request": request, "original_snapshot_SHA256": sha256(source).hexdigest(),
                 "targets": {parent: [entry["node"] for entry in entries]}}
        base["PARENTS"] = (parent,)
        result["launch_attempted"] = True
        result["submission"] = base["run"](scope, publication)
    return result


def load(path, pin):
    namespace = {"__name__": "frozen_rollover_dependency"}
    exec(compile(exact(path, pin, 64 << 10), str(path), "exec"), namespace)
    return namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("calendar", "adapter", "base"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--calendar-sha", required=True)
    parser.add_argument("--publication", required=True)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    calendar = json.loads(exact(args.calendar, args.calendar_sha, 128 << 10))
    os.umask(0o077)
    result = run(calendar, args.index, args.publication, load(args.adapter, calendar["adapter_SHA256"]),
                 load(args.base, BASE), args.check_only)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
