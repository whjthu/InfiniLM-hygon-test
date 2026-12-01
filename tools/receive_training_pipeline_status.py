"""Save a small read-only training pipeline observation for the local workbench."""
from argparse import ArgumentParser
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import sys

from cluster_workbench_core import timestamp, write_atomic
from training_pipeline_contracts import STAGES, digest, identifier, need

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "local-only/training-pipeline-workbench.json"
STATES = {"PASSED", "READY", "WAITING_PREDECESSOR", "QUEUED", "SUBMITTED", "RUNNING",
          "COMPLETING", "SUSPENDED", "RESIZING", "RECONCILE", "FAILED"}


def sanitize(value, now):
    need(type(value.get("schema")) is int and value["schema"] == 1, "Unrecognized pipeline snapshot")
    observed = timestamp(value["queried_utc"])
    need(observed <= now + timedelta(seconds=60), "Pipeline snapshot is in the future")
    runs = value["runs"]
    need(isinstance(runs, list) and len(runs) <= 200, "Invalid pipeline observation extent")
    output = []
    seen = set()
    for run in runs:
        need(identifier(run.get("case")) and identifier(run.get("run_id")) and run["run_id"] not in seen
             and run.get("profile") in {"stage3", "domain"} and digest(run.get("spec_sha256")),
             "Production run identity mismatch")
        seen.add(run["run_id"])
        stages = run["stages"]
        need([row["stage"] for row in stages] == list(STAGES), "Expected all ordered stages")
        safe = []
        for row in stages:
            need(row["state"] in STATES, "Unknown stage observation")
            clean = {key: row.get(key) for key in ("stage", "state", "attempt", "observed_utc", "reason",
                                                   "started_utc", "job_id", "expected_outcome", "estimate_seconds")}
            for field in ("observed_utc", "started_utc"):
                if clean[field]:
                    timestamp(clean[field])
            for field in ("reason", "job_id", "expected_outcome"):
                need(clean[field] is None or isinstance(clean[field], str) and len(clean[field]) <= 500,
                     f"Invalid stage {field}")
            for field in ("attempt", "estimate_seconds"):
                need(clean[field] is None or type(clean[field]) is int and clean[field] > 0, f"Invalid stage {field}")
            safe.append(clean)
        output.append(dict(run_id=run["run_id"], case=run["case"], profile=run["profile"], stages=safe,
                           delivered=all(row["state"] == "PASSED" for row in safe)))
    return dict(schema=1, queried_utc=observed.isoformat(), runs=output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.parse_args()
    raw = sys.stdin.buffer.read((1 << 20)+1)
    need(0 < len(raw) <= 1 << 20, "Expected up to 1 MiB of pipeline status on stdin")
    value = sanitize(json.loads(raw), datetime.now(timezone.utc))
    if TARGET.is_file():
        previous = json.loads(TARGET.read_bytes())
        need(timestamp(previous["queried_utc"]) <= timestamp(value["queried_utc"]), "Refusing to replace a newer snapshot")
    TARGET.parent.mkdir(exist_ok=True)
    write_atomic(TARGET, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"工作台读入 {len(value['runs'])} 条管线记录")


if __name__ == "__main__":
    main()
