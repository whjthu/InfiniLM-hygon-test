"""Shortlist original standby steps for exact release verification."""
from datetime import timedelta

from cluster_workbench_core import read_json, timestamp


def running(review):
    active = {}
    for parent, group in review["parents"].items():
        for node, rows in group["gpu_steps_by_node"].items():
            for row in rows:
                if row["state"] == "RUNNING":
                    active.setdefault(node, []).append({**row, "node": node, "parent": parent})
    return active


def membership(review):
    return {parent: tuple(sorted(row["members"])) for parent, row in review["parents"].items()}


def shortlist(current, previous, reserved, *, horizon_minutes=30, earlier=()):
    """A missing step is a request to verify, never a release or launch permit."""
    now = timestamp(current["utc"])
    active = running(current)
    limit = now + timedelta(minutes=horizon_minutes)
    upcoming = []
    for node, rows in active.items():
        if node in reserved or len(rows) != 1:
            continue
        row = rows[0]
        if row["standby"] and row.get("deadline"):
            ends = timestamp(row["deadline"])
            if now < ends <= limit:
                upcoming.append({key: row[key] for key in ("node", "parent", "id", "deadline")})
    comparable = (previous is not None and membership(previous) == membership(current)
                  and timedelta() < now - timestamp(previous["utc"]) <= timedelta(minutes=35))
    needs_original = []
    if comparable:
        current_membership = membership(current)
        last_running = {}
        for review in sorted((*earlier, previous), key=lambda row: timestamp(row["utc"])):
            age = now - timestamp(review["utc"])
            if timedelta() < age <= timedelta(minutes=35) and membership(review) == current_membership:
                last_running.update(running(review))
        for node, rows in last_running.items():
            if node in reserved or node in active or len(rows) != 1:
                continue
            old = rows[0]
            if old["standby"]:
                needs_original.append({key: old[key] for key in ("node", "parent", "id", "label")})
    return dict(observed_utc=current["utc"], previous_utc=previous["utc"] if comparable else None,
                needs_original=sorted(needs_original, key=lambda row: (row["parent"], row["node"])),
                upcoming=sorted(upcoming, key=lambda row: (row["deadline"], row["node"])))


def from_archive(root, config, current_path, reserved):
    directory = root / config["directory"]
    files = sorted(directory.glob(config["glob"]), key=lambda path: path.stat().st_mtime_ns)
    selected = read_json(current_path)
    if selected.get("rc") != 0 or selected.get("remote_outcome") != "RESPONSE_OBSERVED":
        raise ValueError("Latest runtime receipt is not an observed scheduler result")
    data = selected["response"]
    now = timestamp(data["utc"])
    recent = []
    for path in files[-config["limit"]:]:
        doc = read_json(path)
        if doc.get("rc") != 0 or doc.get("remote_outcome") != "RESPONSE_OBSERVED":
            continue
        response = doc["response"]
        at = timestamp(response["utc"])
        if membership(response) == membership(data) and timedelta() < now - at <= timedelta(minutes=35):
            recent.append(response)
    recent.sort(key=lambda row: timestamp(row["utc"]))
    return shortlist(data, recent[-1] if recent else None, reserved, earlier=recent[:-1])
