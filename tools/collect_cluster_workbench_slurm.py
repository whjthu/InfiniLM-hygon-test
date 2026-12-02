"""Read a bounded Slurm controller snapshot for owned allocations.

The authenticated caller supplies the request id and allocation ids. This
collector performs no writes or steps and does not infer physical GPU activity.
"""
from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import subprocess

HEARTBEAT_NAME = "workbench-node-heartbeat-v1"

def fields(line):
    return dict(token.split("=", 1) for token in line.split() if "=" in token)


def card_count(tres, resource):
    match = re.search(r"(?:^|,)"+re.escape(resource)+r"=(\d+)(?:,|$)", tres)
    return int(match[1]) if match else 0


def step_deadline(start, limit, parent_end):
    """Infer the scheduler time limit, which is distinct from an outcome ETA."""
    if not start or not limit:
        return None
    match = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d\d):(\d\d)", limit)
    if not match:
        return None
    days, hours, minutes, seconds = (int(value or 0) for value in match.groups())
    if minutes >= 60 or seconds >= 60:
        return None
    try:
        begins = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
        ends = begins + timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)
        if parent_end and parent_end[0].isdigit():
            ends = min(ends, datetime.fromisoformat(parent_end).replace(tzinfo=timezone.utc))
    except (ValueError, OverflowError):
        return None
    return ends.isoformat() if ends >= begins else None


def read(*args):
    process = subprocess.run(args, env=dict(os.environ, LC_ALL="C", TZ="UTC", SLURM_TIME_FORMAT="standard"),
                             capture_output=True, text=True, check=True, timeout=9)
    if process.stderr or len(process.stdout) > 2 << 20:
        raise ValueError("Unusable Slurm controller response")
    return process.stdout.splitlines()


def collect(request, identifiers, resource, standby_prefix, *, query=read, observer_uid=None, training_root=None):
    if observer_uid is None:
        observer_uid = os.getuid()
    parents = {}
    known = set()
    binding_dir = None
    if training_root is not None:
        from cluster_workbench_training import BINDINGS
        binding_dir = training_root / BINDINGS
    for jid in identifiers:
        job, = map(fields, query("scontrol", "show", "job", "-o", jid))
        if job.get("JobId") != jid or not job.get("UserId", "").endswith(f"({observer_uid})"):
            raise ValueError("Parent allocation is not owned by the observer")
        members = query("scontrol", "show", "hostnames", job["NodeList"])
        membership = set(members)
        if not members or len(members) != len(membership) or known & membership:
            raise ValueError("Missing, repeated or nonexclusive allocation membership")
        known.update(membership)
        cards = card_count(job.get("AllocTRES", ""), resource)
        if cards == 0:
            raise ValueError(f"No {resource} in parent allocation {jid}")
        rows = defaultdict(list)
        pending = []
        support = []
        seen = set()
        heartbeat_steps = []
        for line in query("scontrol", "show", "step", "-o", jid):
            row = fields(line)
            handle = row.get("StepId", "")
            step_cards = card_count(row.get("TRES", ""), resource)
            if (not step_cards and row.get("Name") == HEARTBEAT_NAME and row.get("State") == "RUNNING"
                    and re.fullmatch(re.escape(jid)+r"\.\d+", handle)):
                heartbeat_steps.append(handle)
            if not re.fullmatch(re.escape(jid)+r"\.\d+", handle):
                continue
            if not step_cards:
                try:
                    registered_support = (binding_dir is not None and row.get("State") == "RUNNING"
                                          and not row.get("Name", "").startswith((standby_prefix, HEARTBEAT_NAME))
                                          and "gres/" not in row.get("TRES", "")
                                          and (binding_dir / (handle + ".json")).is_file())
                except OSError:
                    registered_support = False
                if not registered_support:
                    continue
            if handle in seen or step_cards > cards:
                raise ValueError("Ambiguous numbered DCU step")
            seen.add(handle)
            row_state, label = row["State"], row["Name"]
            detail = dict(id=handle, state=row_state, cards=step_cards, label=label,
                          standby=label.startswith(standby_prefix))
            if row_state == "PENDING":
                detail["pending_reason"] = row.get("Reason")
                pending.append(detail)
                continue
            nodelist = row.get("NodeList", "")
            try:
                step_nodes = query("scontrol", "show", "hostnames", nodelist) if any(
                    symbol in nodelist for symbol in ("[", ",")) else [nodelist]
            except (OSError, ValueError, subprocess.SubprocessError):
                if not step_cards:
                    continue
                raise
            if not step_nodes or len(step_nodes) != len(set(step_nodes)) or not membership.issuperset(step_nodes):
                if not step_cards:
                    continue
                raise ValueError("DCU step placement is outside the original allocation")
            detail["started"] = row.get("StartTime")
            detail["deadline"] = step_deadline(detail["started"], row.get("TimeLimit"), job.get("EndTime"))
            if not step_cards:
                support.append({**detail, "nodes": step_nodes, "parent": jid})
            else:
                for node in step_nodes:
                    rows[node].append(detail)
        parents[jid] = dict(state=job["JobState"], end=job.get("EndTime"), cards=cards,
                            members=members, gpu_steps_by_node=dict(rows), pending_gpu_steps=pending,
                            heartbeat_steps=heartbeat_steps, support_steps=support)
    observed = dict(request=request, utc=datetime.now(timezone.utc).isoformat(), parents=parents)
    if training_root is not None:
        from cluster_node_heartbeat import observe as observe_nodes
        from cluster_workbench_training import observe
        running = {row["id"]: row for parent in parents.values() for rows in parent["gpu_steps_by_node"].values()
                   for row in rows if row["state"] == "RUNNING" and not row["standby"]}
        running.update((row["id"], row) for parent in parents.values() for row in parent["support_steps"])
        try:
            observed["training"] = {"runs": observe(training_root, running.values())}
        except (OSError, ValueError):
            observed["training"] = {"runs": {}, "error": "SHARED_ROOT_UNAVAILABLE"}
        observed["training"]["utc"] = datetime.now(timezone.utc).isoformat()
        observed["nodeHeartbeats"] = observe_nodes(training_root, parents, datetime.now(timezone.utc))
    return observed


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("request")
    parser.add_argument("parents", nargs="+")
    parser.add_argument("--resource", default="gres/dcu")
    parser.add_argument("--standby-prefix", required=True)
    parser.add_argument("--training-root", type=Path)
    args = parser.parse_args()
    if (not args.standby_prefix or not re.fullmatch("[a-f0-9]{32}", args.request) or
        not 1 <= len(args.parents) == len(set(args.parents)) <= 8 or
        not all(re.fullmatch("[0-9]+", jid) for jid in args.parents)):
        parser.error("Expected a unique request and distinct numeric allocation IDs")
    print(json.dumps(collect(args.request, args.parents, args.resource, args.standby_prefix,
                             training_root=args.training_root),
                     sort_keys=True, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
