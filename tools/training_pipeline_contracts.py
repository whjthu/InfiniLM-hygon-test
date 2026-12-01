"""Contracts shared by the remote Hygon training pipeline (Python 3.10+)."""
from hashlib import sha256
import json
import math
import re
from pathlib import Path, PurePosixPath

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
DIGEST = re.compile(r"[a-f0-9]{64}")
STAGES = ("prepare", "reference", "first_step", "train", "resume", "performance", "evaluate", "deliver")
NUMERICAL = {"loss", "gradients_before_clip", "gradients_after_clip", "update", "optimizer_state"}


def need(value, message):
    if not value:
        raise ValueError(message)


def identifier(value):
    return isinstance(value, str) and ID.fullmatch(value) is not None


def read_json(path):
    with path.open("rb") as stream:
        raw = stream.read((4 << 20) + 1)
    need(len(raw) <= 4 << 20, f"Oversized manifest: {path.name}")
    def unique(pairs):
        result = dict(pairs)
        need(len(result) == len(pairs), "Duplicate JSON field")
        return result
    return json.loads(raw, object_pairs_hook=unique, parse_constant=lambda word: need(False, word))


def sha_file(path):
    hasher = sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            hasher.update(block)
    return hasher.hexdigest()


def sha_json(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def relative_file(root, spelling, *, exists=True):
    need(isinstance(spelling, str) and spelling and "\\" not in spelling and ":" not in spelling, "Invalid relative path")
    path = PurePosixPath(spelling)
    need(not path.is_absolute() and path.parts and ".." not in path.parts, f"Path is outside run root: {spelling}")
    target = (root / path).resolve(strict=exists)
    need(target.is_relative_to(root.resolve()), f"Path resolves outside run root: {spelling}")
    return target


def digest(value):
    return isinstance(value, str) and DIGEST.fullmatch(value) is not None


def finite(value, minimum=0):
    return type(value) in (int, float) and math.isfinite(value) and value >= minimum


def artifact(root, record):
    need(set(record) == {"path", "sha256", "bytes"}, "Expected path, SHA-256 and size for an artifact")
    path = relative_file(root, record["path"])
    need(path.is_file() and type(record["bytes"]) is int and path.stat().st_size == record["bytes"] > 0,
         f"Artifact size or type mismatch: {record['path']}")
    need(digest(record["sha256"]) and sha_file(path) == record["sha256"], f"Artifact SHA mismatch: {record['path']}")
    return path


def spec_contract(spec):
    need(spec.get("schema") == 1 and spec.get("profile") in {"stage3", "domain", "smoke"}, "Unknown pipeline schema/profile")
    need(identifier(spec.get("run_id")) and identifier(spec.get("case")), "Invalid run or case ID")
    need((spec["profile"] == "smoke") == spec["case"].startswith("smoke."), "Smoke and production IDs must be distinct")
    plan = spec["plan"]
    for name in ("updates", "resume_step", "evaluation_examples"):
        need(type(plan.get(name)) is int and plan[name] > 0, f"Invalid plan {name}")
    need(0 < plan["resume_step"] < plan["updates"], "Resume step must be inside the actual training window")
    need(finite(plan.get("numeric_tolerance")), "Missing numerical tolerance")
    metrics = plan["evaluation_metrics"]
    need(isinstance(metrics, dict) and metrics
         and all(identifier(key) and direction in {"higher", "lower"} for key, direction in metrics.items()),
         "Missing fixed evaluation metrics and directions")
    if spec["profile"] == "domain":
        need(finite(plan.get("minimum_improvement")), "Missing frozen domain target")
        need(plan["minimum_improvement"] > 0, "Domain improvement must be positive")
    if spec["profile"] == "stage3":
        need(plan.get("throughput_ratio") == .9 and plan.get("maximum_relative_degradation") == .05,
             "Stage 3 uses the existing 90% / 5% thresholds")
        need(digest(plan.get("a100_launch_sha256")), "Stage 3 requires the frozen A100 launch")
    if spec["profile"] != "smoke":
        need(type(plan.get("cards")) is int and plan["cards"] > 0, "Expected a frozen accelerator count")
    need(set(spec["stages"]) == set(STAGES), "Required stages are missing")
    for stage in STAGES:
        item = spec["stages"][stage]
        required = {"script", "sha256", "args", "timeout_seconds", "mode"}
        need(required <= set(item) <= required | {"estimate_seconds", "expected_outcome"}, f"Unknown stage fields: {stage}")
        need(digest(item["sha256"]) and isinstance(item["args"], list)
             and all(isinstance(arg, str) and "\0" not in arg for arg in item["args"]), f"Invalid executable contract: {stage}")
        need(item["mode"] in {"host", "slurm"} and type(item["timeout_seconds"]) is int
             and 0 < item["timeout_seconds"] <= 86400, f"Invalid execution mode or timeout: {stage}")
        need(spec["profile"] != "smoke" or item["mode"] == "host", "Smoke cannot submit Slurm work")
        if spec["profile"] != "smoke" and stage in {"first_step", "train", "resume", "performance"}:
            need(item["mode"] == "slurm", f"Production {stage} requires original Slurm evidence")
        if "estimate_seconds" in item:
            need(type(item["estimate_seconds"]) is int and 0 < item["estimate_seconds"] <= 86400, "Invalid stage estimate")
        if "expected_outcome" in item:
            need(isinstance(item["expected_outcome"], str) and 0 < len(item["expected_outcome"]) <= 240,
                 "Invalid stage deliverable description")
    return spec


def verify_result(stage, result, spec, accepted, store, *, workspace):
    """Check conclusions and on-store evidence before advancing the pipeline."""
    need(set(result) == {"identity", "status", "artifacts", "metrics"} and result["status"] == "passed",
         f"{stage}: proof did not declare a passed stage")
    records = result["artifacts"]
    need(isinstance(records, dict) and records and all(identifier(key) for key in records), f"{stage}: missing named evidence")
    for record in records.values():
        artifact(store, record)
    m, plan = result["metrics"], spec["plan"]
    tolerance = plan["numeric_tolerance"]

    def same_input():
        need(m.get("input_sha256") == accepted["reference"]["metrics"]["input_sha256"], f"{stage}: reference input differs")

    if stage == "prepare":
        need({"assets", "splits"} <= records.keys(), "Missing asset and split manifests")
        splits = read_json(artifact(store, records["splits"]))
        need(set(splits) == {"train", "development", "holdout"}, "Expected three named splits")
        seen = set()
        for name in ("train", "development", "holdout"):
            group = splits[name]
            need(isinstance(group, list) and group and all(digest(x) for x in group)
                 and len(set(group)) == len(group) and not seen.intersection(group),
                 f"Invalid or overlapping split hashes: {name}")
            seen.update(group)
        if spec["profile"] != "smoke":
            manifest = read_json(artifact(store, records["assets"]))
            need(set(manifest) == {"dataset", "weights"} and manifest["dataset"] and manifest["weights"],
                 "Expected verified shared-storage dataset and weights")
            for group in manifest.values():
                for record in group:
                    path = artifact(workspace, record)
                    need_shared_storage(path)
    elif stage == "reference":
        need("reference" in records and digest(m.get("input_sha256")) and digest(m.get("initial_state_sha256"))
             and m.get("split_sha256") == accepted["prepare"]["artifacts"]["splits"]["sha256"],
             "Incomplete reference input or initial state")
    elif stage == "first_step":
        same_input()
        errors = m.get("numeric_errors")
        need("comparison" in records and type(m.get("updates")) is int and m["updates"] == 1
             and m.get("initial_state_sha256") == accepted["reference"]["metrics"]["initial_state_sha256"]
             and isinstance(errors, dict) and set(errors) == NUMERICAL
             and all(finite(value) and value <= tolerance for value in errors.values()),
             "First optimizer update or numerical alignment failed")
    elif stage == "train":
        need({"checkpoint", "resume_checkpoint", "trace"} <= records.keys() and type(m.get("updates")) is int
             and m["updates"] == plan["updates"] and m.get("saved_step") == plan["resume_step"]
             and identifier(m.get("process_id")),
             "Training updates or checkpoints do not match the plan")
    elif stage == "resume":
        train = accepted["train"]
        need({"comparison", "checkpoint"} <= records.keys() and identifier(m.get("process_id"))
             and m["process_id"] != train["metrics"]["process_id"]
             and m.get("resume_state_sha256") == train["artifacts"]["resume_checkpoint"]["sha256"]
             and type(m.get("updates")) is int and m["updates"] == plan["updates"] - plan["resume_step"]
             and m.get("continuous_state_sha256") == train["artifacts"]["checkpoint"]["sha256"]
             and finite(m.get("numeric_error")) and m["numeric_error"] <= tolerance,
             "Independent recovery, checkpoint identity or numerical comparison failed")
    elif stage == "performance":
        from statistics import median
        samples = m.get("target")
        reference = m.get("reference")
        need("timings" in records and isinstance(samples, list) and isinstance(reference, list)
             and len(samples) == len(reference) == 3 and all(finite(x) and x > 0 for x in samples + reference)
             and digest(m.get("timing_contract_sha256"))
             and m["timing_contract_sha256"] == accepted["reference"]["metrics"].get("timing_contract_sha256")
             and reference == accepted["reference"]["metrics"].get("throughput_samples"),
             "Incomplete or incompatible timing samples")
        if spec["profile"] == "stage3":
            need(median(samples) / median(reference) >= .9, "Stage 3 throughput below 90%")
    elif stage == "evaluate":
        need("scores" in records and m.get("examples") == plan["evaluation_examples"]
             and type(m.get("failures")) is int and 0 <= m["failures"] <= m["examples"]
             and m.get("split_sha256") == accepted["prepare"]["artifacts"]["splits"]["sha256"]
             and m.get("model_sha256") == accepted["train"]["artifacts"]["checkpoint"]["sha256"]
             and isinstance(m.get("scores"), dict) and set(m["scores"]) == set(plan["evaluation_metrics"]),
             "Independent evaluation inputs or scores are incomplete")
        for key, aim in plan["evaluation_metrics"].items():
            score = m["scores"][key]
            reference = accepted["reference"]["metrics"]["holdout_scores"][key]
            need(finite(score.get("target")) and finite(reference) and score.get("reference") == reference,
                 f"{key}: evaluated reference differs from the frozen reference")
            direction = 1 if aim == "higher" else -1
            if spec["profile"] == "stage3":
                need(direction * (score["target"] - reference) >= -.05 * reference,
                     f"{key}: Stage 3 evaluation degradation exceeds 5%")
            elif spec["profile"] == "domain":
                control = accepted["reference"]["metrics"]["holdout_controls"][key]
                need(finite(control) and score.get("control") == control
                     and min(direction * (score["target"] - reference), direction * (score["target"] - control))
                     >= plan["minimum_improvement"], f"{key}: frozen domain improvement threshold was not met")
    elif stage == "deliver":
        need({"model", "manifest"} <= records.keys() and identifier(m.get("verification_process_id"))
             and m["verification_process_id"] not in {accepted[name]["metrics"]["process_id"] for name in ("train", "resume")}
             and m.get("reloaded_sha256") == records["model"]["sha256"]
             and records["model"]["sha256"] == accepted["train"]["artifacts"]["checkpoint"]["sha256"],
             "Delivery did not independently reload the evaluated model")
    return result


def need_shared_storage(path):
    import subprocess
    need(path.exists(), f"The shared-storage path is inaccessible: {path}")
    process = subprocess.run(["stat", "-f", "-c", "%T", "--", str(path)], capture_output=True,
                             text=True, check=True, timeout=10)
    filesystem = process.stdout.strip().lower()
    need(filesystem in {"afs", "openafs", "nfs", "nfs4"},
         f"Expected a shared AFS or NFS mount, got {filesystem!r}: {path}")
    return filesystem
