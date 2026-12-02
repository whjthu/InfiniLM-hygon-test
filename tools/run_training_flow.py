"""Run a training sequence and publish the exact step, outputs and failure."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import subprocess
import sys

from cluster_node_heartbeat import write_snapshot
from training_pipeline_contracts import identifier, need, read_json, relative_file, sha_json


def stamp():
    return datetime.now(timezone.utc).isoformat()


def validate(value):
    stages = value["stages"]
    need(value.get("schema") == 1 and isinstance(stages, list) and stages, "Invalid training sequence")
    names = [row["name"] for row in stages]
    need(len(names) == len(set(names)) and all(identifier(n) for n in names), "Duplicate or invalid step name")
    for step in stages:
        required = {"name", "does", "command", "outputs"}
        need(required <= set(step) <= required | {"entry", "remaining"}, "Expected description, command and completion outputs")
        need(isinstance(step["does"], str) and step["does"].strip(), "Describe what the step does")
        need(isinstance(step["command"], list) and step["command"]
             and all(isinstance(v, str) and "\0" not in v for v in step["command"]), "Expected a literal argv")
        need(isinstance(step["outputs"], list) and step["outputs"] and all(isinstance(v, str) for v in step["outputs"]),
             "Expected named output files")
        if "entry" in step:
            need(isinstance(step["entry"], str) and step["entry"] in step["command"],
                 "Stage entry must be an exact argument of the command")
        if "remaining" in step:
            need(isinstance(step["remaining"], str) and step["remaining"].strip(),
                 "Partially implemented stages must explain what is missing")
    return stages


def outputs_at(root, paths):
    checked = {}
    for name in paths:
        path = relative_file(root, name, exists=False)
        if path.is_file():
            checked[name] = path.stat().st_size
    return checked


def run_flow(root, plan, *, call=subprocess.run):
    """Keep the last committed state and retry the first incomplete step on restart."""
    stages = validate(plan)
    root.mkdir(parents=True, exist_ok=True)
    state_file = root / "flow-state.json"
    progress = read_json(state_file) if state_file.is_file() else dict(schema=1, plan_sha256=sha_json(plan), current=None,
        steps=[{k: step[k] for k in ("name", "does", "outputs")} | {"state": "pending", "attempts": 0} for step in stages])
    need(progress["plan_sha256"] == sha_json(plan), "Use a separate run directory for a different plan")
    upstream_changed = False
    for stage, row in zip(stages, progress["steps"], strict=True):
        outputs = outputs_at(root, stage["outputs"])
        if not upstream_changed and row["state"] == "passed" and all(outputs.get(name, 0) > 0 for name in stage["outputs"]):
            continue
        upstream_changed = True
        row["attempts"] += 1
        logfile = f"{stage['name']}-{row['attempts']:03}.log"
        row.update(state="running", started=stamp(), ended=None, error=None, log=logfile, exit=None)
        progress["current"] = stage["name"]
        write_snapshot(state_file, progress)
        try:
            with (root / logfile).open("xb") as log:
                result = call(stage["command"], cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                              env={**os.environ, "TRAINING_FLOW_DIR": str(root)})
            status = result.returncode
            error = f"命令退出 {status}" if status else None
        except OSError as exc:
            status, error = None, str(exc)
        outputs = outputs_at(root, stage["outputs"])
        missing = [name for name in stage["outputs"] if outputs.get(name, 0) <= 0]
        if not error and missing:
            error = "缺少非空输出：" + ", ".join(missing)
        row.update(state="failed" if error else "passed", ended=stamp(), exit=status, error=error, actual=outputs)
        write_snapshot(state_file, progress)
        if error:
            return False
    progress["current"] = None
    write_snapshot(state_file, progress)
    return True


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    import fcntl
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / ".flow.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return 0 if run_flow(args.run_dir.resolve(), read_json(args.plan)) else 1


if __name__ == "__main__":
    sys.exit(main())
