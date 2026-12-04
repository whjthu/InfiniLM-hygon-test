"""Read bounded training metadata and optimizer-step metrics from shared storage."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile


STEP = re.compile(r"[0-9]+\.[0-9]+")
MAX_TAIL = 128 << 10
POINTS_PER_SERIES = 120
BINDINGS = ".workbench-training"
KINDS = {"training", "inference", "operator", "evaluation", "data"}
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
ROLES = {"train", "rollout", "reward", "evaluate", "worker", "other"}


def distributed_run(run_id, attempt, role, title):
    if all(value is None for value in (run_id, attempt, role, title)):
        return None
    if (not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id) or not count(attempt)
            or role not in ROLES):
        raise ValueError("Expected run ID, positive attempt, role and shared title")
    return {"id": run_id, "attempt": attempt, "role": role, "title": label(title)}


def safe_path(root, value):
    relative = PurePosixPath(value)
    if not value or relative.is_absolute() or ".." in relative.parts or "\\" in value:
        raise ValueError("Expected a relative path inside the shared root")
    path = root.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Path escapes the shared root")
    return path


def load_json(path, limit):
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("Expected a regular file")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("JSON exceeds the collection limit")
    return json.loads(raw)


def label(value, size=300):
    if not isinstance(value, str) or not 0 < len(value) <= size or not value.isprintable():
        raise ValueError("Invalid display field")
    return value


def count(value):
    if type(value) is not int or not 0 <= value < 2**53:
        raise ValueError("Invalid training counter")
    return value


def script_metadata(root, script):
    path = safe_path(root, label(script))
    if path.suffix not in {".py", ".sh", ".ps1"} or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("Expected the exact training script")
    with path.open("rb") as stream:
        raw = stream.read((2 << 20) + 1)
    if len(raw) > 2 << 20:
        raise ValueError("Training script exceeds the collection limit")
    return {"path": script, "sha256": hashlib.sha256(raw).hexdigest()}


def metrics_file(root, run, metric, point_limit):
    path = safe_path(run, label(metric["path"]))
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Expected a regular metrics file")
    mode = metric["format"]
    if mode == "trainer_state":
        rows = load_json(path, 4 << 20)["log_history"]
        truncated = False
    elif mode == "jsonl":
        with path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            offset = max(0, info.st_size - MAX_TAIL)
            if offset:
                stream.seek(offset - 1)
                aligned = stream.read(1) == b"\n"
            else:
                aligned = True
            raw = stream.read(info.st_size - offset)
        lines = raw.split(b"\n")
        # Never consume the last line until the writer commits its newline.
        rows = []
        for line in lines[0 if aligned else 1:-1]:
            try:
                rows.append(json.loads(line))
            except (ValueError, UnicodeError):
                rows.append(None)
        truncated = bool(offset)
    else:
        raise ValueError("Unknown metrics format")
    raw_seen = defaultdict(dict)
    conflicts = set()
    bad = 0
    fields = {
        "loss": label(metric.get("loss_field", "loss"), 96),
        "eval_loss": label(metric.get("eval_loss_field", "eval_loss"), 96),
        "step_wall_s": label(metric.get("step_wall_field", "step_wall_s"), 96),
    }
    for row in rows:
        if not isinstance(row, dict):
            bad += 1
            continue
        if row.get("rank", 0) != 0 or not (fields["loss"] in row or fields["eval_loss"] in row):
            continue
        try:
            step = count(row[metric.get("step_field", "global_step" if mode == "jsonl" else "step")])
            for key, field in fields.items():
                if field not in row:
                    continue
                value = row[field]
                if key == "step_wall_s" and (fields["loss"] not in row or type(value) not in (int, float)
                                              or not 0 < value < float("inf")):
                    continue
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError("Non-finite loss")
                if (key, step) in conflicts:
                    continue
                if step in raw_seen[key] and raw_seen[key][step] != value:
                    conflicts.add((key, step))
                    del raw_seen[key][step]
                    bad += 1
                    continue
                raw_seen[key][step] = value
        except (KeyError, ValueError, OverflowError):
            bad += 1
    series = {}
    for key, values in raw_seen.items():
        if key == "step_wall_s":
            continue
        ordered = sorted(values.items())
        if len(ordered) > point_limit:
            last = len(ordered) - 1
            ordered = [ordered[i * last // (point_limit - 1)] for i in range(point_limit)]
        series[key] = ordered
    timings = raw_seen.get("step_wall_s", {})
    if timings:
        series["step_seconds"] = [(step, timings[step]) for step, _ in series.get("loss", []) if step in timings]
    return dict(path=path.relative_to(root).as_posix(), series=series, skipped=bad, tail=truncated,
                modified=datetime.fromtimestamp(info.st_mtime, timezone.utc).isoformat())


def details(root, relative, point_limit=POINTS_PER_SERIES):
    run = safe_path(root, relative)
    doc = load_json(safe_path(run, "workbench.json"), 16 << 10)
    if type(doc.get("schema")) is not int or doc["schema"] != 1:
        raise ValueError("Unknown training manifest")
    data = doc["dataset"]
    dataset = {key: label(data[key]) for key in ("name", "version", "manifest") if key in data}
    if "name" not in dataset:
        raise ValueError("Missing dataset name")
    dataset.update({key: count(data[key]) for key in ("train", "dev", "test") if key in data})
    if "sha256" in data:
        digest = data["sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid dataset digest")
        dataset["sha256"] = digest
    script = script_metadata(root, doc["script"])
    if "repo_script" in doc:
        script["repo"] = label(doc["repo_script"])
    result = dict(title=label(doc["title"]), model=label(doc["model"]), method=label(doc["method"]),
                  dataset=dataset, script=script, runDir=relative,
                  targetSteps=count(doc["target_steps"]) if "target_steps" in doc else None)
    try:
        result["metrics"] = metrics_file(root, run, doc["metrics"], point_limit)
    except (OSError, KeyError, ValueError, TypeError):
        result["metrics"] = None
        result["metricPath"] = label(doc["metrics"]["path"])
    try:
        decision = load_json(safe_path(run, "training-control-decision.json"), 4096)
        if decision.get("schema") == 1:
            result["control"] = {key: label(decision[key], 96) for key in ("action", "phase", "reason") if key in decision}
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        pass
    return result


def observe(root, steps):
    root = root.resolve(strict=True)
    bindings = safe_path(root, BINDINGS)
    output = {}
    steps = list(steps)
    limit = min(POINTS_PER_SERIES, max(2, 720 // max(1, len(steps))))
    for step in steps:
        handle = step["id"]
        if not STEP.fullmatch(handle):
            continue
        try:
            binding = load_json(safe_path(bindings, handle + ".json"), 4096)
            if (binding["step"], binding["job_name"], binding["started"]) != (
                    handle, step["label"], step.get("started")) or not step.get("started"):
                output[handle] = {"status": "IDENTITY_MISMATCH"}
                continue
            run = label(binding["run_dir"])
            kind = binding.get("kind", "training")
            if kind not in KINDS:
                raise ValueError("Unknown workbench job kind")
            run_group = binding.get("distributed")
            if run_group is not None:
                run_group = distributed_run(run_group["id"], run_group["attempt"], run_group["role"], run_group["title"])
        except FileNotFoundError:
            continue
        except (OSError, KeyError, ValueError, TypeError, AttributeError):
            output[handle] = {"status": "UNREADABLE_BINDING"}
            continue
        try:
            info = (details(root, run, limit) if kind == "training" else
                    {"title": label(binding["title"]), "runDir": run})
            output[handle] = {"status": "OBSERVED", "kind": kind, **info}
        except (OSError, KeyError, ValueError, TypeError, AttributeError):
            output[handle] = {"status": "UNREADABLE_MANIFEST"}
        if run_group is not None:
            output[handle]["distributed"] = run_group
    return output


def register(root, relative, step, job_name, started, *, kind="training", title=None,
             run_id=None, attempt=None, role=None, run_title=None):
    root = root.resolve(strict=True)
    if not STEP.fullmatch(step) or datetime.fromisoformat(started).year < 2000:
        raise ValueError("Expected exact Slurm step ID and start time")
    label(job_name)
    if kind not in KINDS:
        raise ValueError("Unknown job kind")
    if kind == "training":
        details(root, relative)
    else:
        label(title)
        if not safe_path(root, relative).is_dir():
            raise ValueError("Registered job directory is missing")
    bindings = safe_path(root, BINDINGS)
    bindings.mkdir(mode=0o700, exist_ok=True)
    path = safe_path(bindings, step + ".json")
    record = dict(step=step, job_name=job_name, started=started, run_dir=relative)
    if kind != "training":
        record.update(kind=kind, title=title)
    run_group = distributed_run(run_id, attempt, role, run_title)
    if run_group is not None:
        record["distributed"] = run_group
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=bindings,
                                     prefix=".binding-", delete=False) as stream:
        try:
            json.dump(record, stream, ensure_ascii=False)
            stream.write("\n")
            stream.close()
            try:
                os.link(stream.name, path)
            except FileExistsError:
                previous = load_json(path, 4096)
                if run_group is None:
                    previous.pop("distributed", None)
                if previous != record:
                    raise ValueError("The Slurm step already points to a different run")
        finally:
            stream.close()
            Path(stream.name).unlink(missing_ok=True)


def register_current(root, relative, **tags):
    from collect_cluster_workbench_slurm import fields, read

    if os.environ.get("SLURM_PROCID", "0") != "0":
        return
    handle = os.environ.get("SLURM_JOB_ID", "") + "." + os.environ.get("SLURM_STEP_ID", "")
    if not STEP.fullmatch(handle):
        raise ValueError("Expected a numbered Slurm training step")
    rows = [row for line in read("scontrol", "show", "step", "-o", handle)
            if (row := fields(line)).get("StepId") == handle]
    row, = rows
    if row.get("State") != "RUNNING":
        raise ValueError("Expected a running training step")
    register(root, relative, handle, row["Name"], row["StartTime"], **tags)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("shared_root", type=Path)
    parser.add_argument("run_dir", help="Training directory relative to shared_root")
    parser.add_argument("identity", nargs="*", metavar="SLURM_IDENTITY",
                        help="Optional step ID, job name and exact Slurm StartTime; defaults to current step")
    parser.add_argument("--kind", choices=sorted(KINDS), default="training")
    parser.add_argument("--title")
    parser.add_argument("--run-id")
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--role", choices=sorted(ROLES))
    parser.add_argument("--run-title")
    args = parser.parse_args()
    tags = dict(kind=args.kind, title=args.title, run_id=args.run_id, attempt=args.attempt,
                role=args.role, run_title=args.run_title)
    if not args.identity:
        register_current(args.shared_root, args.run_dir, **tags)
    elif len(args.identity) == 3:
        register(args.shared_root, args.run_dir, *args.identity, **tags)
    else:
        parser.error("Provide step ID, job name and start time together")


if __name__ == "__main__":
    main()
