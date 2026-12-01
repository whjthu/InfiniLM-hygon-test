"""Read registered training and collection runs and queue changes for review."""

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys


REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO / "local-only/long-run-operations"
DATA_TERMINALS = {"COMPLETED", "FAILED"}
SLURM_TERMINALS = DATA_TERMINALS | {
    "BOOT_FAIL", "CANCELLED", "DEADLINE", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "TIMEOUT",
}
ACTIVE = {"PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "SUSPENDED", "REQUEUED", "RESIZING"}
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
STEP_ID = re.compile(r"[0-9]+\.[0-9]+")
CODE = re.compile(r"[A-Za-z0-9_:-]{1,64}")


def read_json(path, limit=256 << 10):
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"Oversized observation: {path.name}")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path.name}")
    return value


def utc(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Missing UTC offset")
    return stamp.astimezone(timezone.utc)


def project_file(value, root, boundary=None):
    file = (root / value).resolve()
    if not file.is_relative_to((boundary or root).resolve()):
        raise ValueError("Run receipt is outside the monitor root")
    return file


def register_runs(root):
    runs = read_json(root / "registry.json").get("runs", [])
    seen = set()
    steps = set()
    for run in runs:
        ident = run["id"]
        if not RUN_ID.fullmatch(ident) or ident in seen:
            raise ValueError("Invalid or duplicate run identity")
        seen.add(ident)
        if run["kind"] == "data":
            project_file(run["state_file"], root, root.parent)
            if type(run["stall_seconds"]) is not int or run["stall_seconds"] < 60:
                raise ValueError("Invalid data heartbeat timeout")
        elif run["kind"] == "slurm":
            step = run["step"]
            if not STEP_ID.fullmatch(step) or step in steps or not run["job_name"]:
                raise ValueError("Invalid or duplicate exact Slurm step")
            steps.add(step)
        else:
            raise ValueError("Unknown run kind")
    return runs


def data_state(run, root, now):
    state = read_json(project_file(run["state_file"], root, root.parent))
    if state["run_id"] != run["id"]:
        raise ValueError("Run identity differs from the receipt")
    kind = state["status"]
    raw_stamp = state["heartbeat_utc"]
    age = (now - utc(raw_stamp)).total_seconds()
    if age < -60:
        raise ValueError("Data heartbeat is in the future")
    details = {"receipt": run["state_file"], "heartbeat_utc": raw_stamp}
    if kind in DATA_TERMINALS:
        result = state.get("terminal_result_path")
        if kind == "COMPLETED" and not result:
            raise ValueError("Completed collection is missing a result")
        if result:
            result_path = project_file(result, root, root.parent)
            if not result_path.is_file():
                raise ValueError("Terminal data receipt refers to a missing result")
            details["result_file"] = result
        code = state.get("error_code")
        if isinstance(code, str) and CODE.fullmatch(code):
            details["error_code"] = code
        return kind, details
    if kind == "RUNNING":
        return ("STALLED" if age > run["stall_seconds"] else "RUNNING"), details
    raise ValueError("Invalid collector state")


def slurm_state(run, snapshot, now):
    observed = utc(snapshot["observed_utc"])
    if not now - timedelta(minutes=20) <= observed <= now + timedelta(minutes=1):
        raise ValueError("Slurm observation is not current")
    matches = [row for row in snapshot["rows"] if row["step"] == run["step"]]
    if len(matches) != 1 or matches[0]["job_name"] != run["job_name"]:
        raise ValueError("Exact Slurm step identity is unconfirmed")
    row = matches[0]
    parts = row["state"].split()
    if not parts:
        raise ValueError("Missing Slurm state")
    kind = parts[0].rstrip("+")
    if kind in ACTIVE:
        return kind, {}
    if kind not in SLURM_TERMINALS:
        raise ValueError("Unrecognized Slurm state")
    end = utc(row["end_utc"])
    if end > observed + timedelta(minutes=1):
        raise ValueError("Terminal Slurm row has an invalid end time")
    exit_code = row["exit_code"]
    if not re.fullmatch(r"[0-9]+:[0-9]+", exit_code):
        raise ValueError("Invalid Slurm exit code")
    if kind == "COMPLETED" and exit_code != "0:0":
        kind = "FAILED"
    return kind, {"step": run["step"], "job_name": run["job_name"], "end_utc": row["end_utc"],
                  "exit_code": exit_code}


def install_tables(db):
    db.execute("CREATE TABLE IF NOT EXISTS observations (run_id TEXT PRIMARY KEY, missing INTEGER NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, payload TEXT NOT NULL, decision TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS claims (event_id TEXT PRIMARY KEY, expires REAL NOT NULL)")


def event_key(run, category):
    return sha256(f"{run['kind']}:{run['id']}:{category}".encode()).hexdigest()


def observe(root, db, now, slurm):
    runs = register_runs(root)
    db.execute("BEGIN IMMEDIATE")
    live = 0
    for run in runs:
        ident = run["id"]
        if db.execute("SELECT 1 FROM events WHERE id=?", (event_key(run, "TERMINAL"),)).fetchone():
            continue
        try:
            state, facts = (data_state(run, root, now) if run["kind"] == "data" else slurm_state(run, slurm, now))
        except (KeyError, OSError, TypeError, ValueError, AttributeError) as error:
            state, facts = "UNOBSERVED", {"reason": type(error).__name__}
        previous = db.execute("SELECT missing FROM observations WHERE run_id = ?", (ident,)).fetchone()
        count = (previous[0] if previous else 0) + 1 if state == "UNOBSERVED" else 0
        db.execute("INSERT INTO observations VALUES (?, ?) ON CONFLICT(run_id) DO UPDATE SET missing=excluded.missing",
                   (ident, count))
        if state in ACTIVE:
            live += 1
            continue
        if state == "UNOBSERVED" and count < 3:
            continue
        category = "TERMINAL" if state in DATA_TERMINALS | SLURM_TERMINALS else state
        event_id = event_key(run, category)
        event = {"event_id": event_id, "run_id": ident, "kind": run["kind"], "state": state,
                 "observed_utc": now.isoformat(), "facts": facts}
        db.execute("INSERT OR IGNORE INTO events (id, payload) VALUES (?, ?)", (event_id, json.dumps(event)))
        if category == "TERMINAL":
            db.execute("UPDATE events SET decision=? WHERE id IN (?, ?) AND decision IS NULL",
                       (f"superseded:{event_id}", event_key(run, "STALLED"), event_key(run, "UNOBSERVED")))
    events = [json.loads(row[0]) for row in db.execute(
        "SELECT events.payload FROM events LEFT JOIN claims ON events.id=claims.event_id "
        "WHERE events.decision IS NULL AND (claims.expires IS NULL OR claims.expires <= ?) ORDER BY events.rowid",
        (now.timestamp(),),
    )]
    db.commit()
    return {"registered": len(runs), "observed_active": live, "events": events}


def acknowledge(root, db, file):
    decision = read_json(project_file(file, root), limit=32 << 10)
    event_id = decision["event_id"]
    row = db.execute("SELECT payload FROM events WHERE id = ?", (event_id,)).fetchone()
    if row is None or json.loads(row[0])["run_id"] != decision["run_id"] or not decision["decision"].strip():
        raise ValueError("Decision receipt does not match the event")
    db.execute("UPDATE events SET decision = ? WHERE id = ? AND decision IS NULL", (file, event_id))
    return {"acknowledged": event_id}


def claim(db, event_id, now):
    db.execute("BEGIN IMMEDIATE")
    event = db.execute("SELECT payload FROM events WHERE id=? AND decision IS NULL", (event_id,)).fetchone()
    if event is None:
        db.commit()
        return {"claimed": False}
    stamp = now.timestamp()
    row = db.execute(
        "INSERT INTO claims VALUES (?, ?) ON CONFLICT(event_id) DO UPDATE SET expires=excluded.expires "
        "WHERE claims.expires <= ?", (event_id, stamp + 3600, stamp),
    )
    db.commit()
    return {"claimed": row.rowcount == 1, "event": json.loads(event[0]) if row.rowcount == 1 else None}


def slurm_snapshot(root, db):
    steps = [run["step"] for run in register_runs(root) if run["kind"] == "slurm" and not db.execute(
        "SELECT 1 FROM events WHERE id=?", (event_key(run, "TERMINAL"),),
    ).fetchone()]
    if not steps:
        return {}
    try:
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(root / "read_slurm.py"), *steps],
                                stdin=subprocess.DEVNULL, capture_output=True, timeout=65, check=True)
        if not 0 < len(result.stdout) <= 256 << 10:
            return {}
        value = json.loads(result.stdout)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--slurm-snapshot", help="Relative path to a fresh exact Slurm accounting observation")
    parser.add_argument("--refresh-slurm", action="store_true", help="Refresh registered steps via the local adapter")
    decision = parser.add_mutually_exclusive_group()
    decision.add_argument("--ack", help="Relative path to the completed Sol decision receipt")
    decision.add_argument("--claim", help="Claim a pending event before starting a Sol decision")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    snapshot = {}
    if args.slurm_snapshot:
        try:
            snapshot = read_json(project_file(args.slurm_snapshot, root))
        except (OSError, ValueError):
            pass
    with sqlite3.connect(root / "events.sqlite3", timeout=3) as db:
        install_tables(db)
        now = datetime.now(timezone.utc)
        if args.ack:
            result = acknowledge(root, db, args.ack)
        elif args.claim:
            result = claim(db, args.claim, now)
        else:
            if args.refresh_slurm:
                snapshot = slurm_snapshot(root, db)
            result = observe(root, db, now, snapshot)
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
