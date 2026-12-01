"""Run or inspect a training pipeline on remote shared storage."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile

from training_pipeline_contracts import (
    STAGES, digest, identifier, need, need_shared_storage, read_json, relative_file, sha_file, sha_json,
    spec_contract, verify_result,
)

SUCCESS = "COMPLETED"
FAILURE = {"BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT"}
ACTIVE = {"PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "SUSPENDED", "REQUEUED", "RESIZING"}
HANDLE = re.compile(r"\d+(?:\.\d+)?")


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_once(path, data):
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode() + b"\n"
    with NamedTemporaryFile(dir=path.parent, prefix=".receipt-", delete=False) as stream:
        staged = Path(stream.name)
        try:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        except OSError:
            stream.close()
            staged.unlink(missing_ok=True)
            raise
    try:
        os.link(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def resolve_root(root, spec, smoke=False):
    if smoke:
        need(spec["profile"] == "smoke", "Only the smoke profile may use a local test store")
    else:
        need(spec["profile"] != "smoke", "Smoke runs require their explicit isolated store")
        need_shared_storage(root)
    return root.resolve(strict=True)


def initialize(root, spec):
    root = root.resolve(strict=True)
    run = root / spec["run_id"]
    need(not run.is_symlink(), "Run directory cannot be a symlink")
    run.mkdir(exist_ok=True, mode=0o700)
    frozen = run / "pipeline.json"
    document = dict(spec=spec, sha256=sha_json(spec))
    try:
        write_once(frozen, document)
    except FileExistsError:
        need(read_json(frozen) == document, "The run ID already belongs to another frozen pipeline")
    return run


def attempts(run, stage):
    base = relative_file(run, stage, exists=False)
    if not base.exists():
        return []
    paths = sorted(base.iterdir())
    need(all(p.is_dir() and not p.is_symlink() and re.fullmatch(r"\d{4}", p.name) for p in paths),
         "Invalid attempt namespace")
    need([p.name for p in paths] == [f"{i:04}" for i in range(1, len(paths) + 1)], "Missing attempt history")
    return paths


def receipt(path, name):
    candidate = path / name
    if not candidate.exists():
        return None
    need(not candidate.is_symlink(), "Control evidence is a symlink")
    return read_json(candidate)


def attempt_state(run, stage):
    history = attempts(run, stage)
    if not history:
        return None, "READY", {}
    directory = history[-1]
    accepted = receipt(directory, "accepted.json")
    if accepted is not None:
        return directory, "PASSED", accepted
    rejected = receipt(directory, "failed.json")
    if rejected is not None:
        return directory, "FAILED", rejected
    external = receipt(directory, "submitted.json")
    if external is not None:
        last = receipt(directory, "slurm-observation.json")
        return directory, (last["state"] if last else "SUBMITTED"), {
            "scheduler": external, "observed_utc": (last or {}).get("observed_utc"),
            "reason": (last or {}).get("reason"),
        }
    return directory, "RECONCILE", {}


def lookup_slurm(submission):
    ident = submission["job_id"]
    need(HANDLE.fullmatch(ident) and identifier(submission["job_name"]) and identifier(submission["owner"]),
         "Invalid scheduler identity")
    columns = "JobIDRaw,JobName%120,State,ExitCode,Start,End,User%64,AllocTRES%160"
    query = subprocess.run(["sacct", "-nP", "--duplicates", "-j", ident, "-o", columns],
                           capture_output=True, check=True, text=True, timeout=20,
                           env=dict(os.environ, TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="standard"))
    need(not query.stderr and len(query.stdout) < 1 << 20, "Noisy or oversized scheduler response")
    rows = [line.split("|") for line in query.stdout.splitlines()]
    matches = [row for row in rows if len(row) == 8 and row[0:2] == [ident, submission["job_name"]]
               and row[6] == submission["owner"]]
    if len(matches) != 1:
        return {"state": "RECONCILE", "reason": "Slurm identity not uniquely visible"}
    row, = matches
    parts = row[2].split()
    state = parts[0].rstrip("+") if parts else ""
    if state in ACTIVE:
        return {"state": "QUEUED" if state in {"PENDING", "CONFIGURING", "REQUEUED"} else state,
                "record": row}
    try:
        start = datetime.fromisoformat(row[4])
        end = datetime.fromisoformat(row[5])
        terminal_valid = end >= start and re.fullmatch(r"\d+:\d+", row[3]) is not None
    except ValueError:
        terminal_valid = False
    if state in {SUCCESS, *FAILURE} and terminal_valid:
        return {"state": state, "record": row}
    return {"state": "RECONCILE", "reason": "Exact terminal evidence incomplete"}


def status(run, spec):
    rows = []
    passed = []
    current_set = False
    for stage in STAGES:
        directory, state, data = attempt_state(run, stage) if run.exists() else (None, "READY", {})
        if state == "PASSED":
            passed.append(stage)
        if state == "READY":
            if current_set:
                state = "WAITING_PREDECESSOR"
            current_set = True
        elif state != "PASSED":
            current_set = True
        config = spec["stages"][stage]
        intent = receipt(directory, "intent.json") if directory else None
        rows.append(dict(stage=stage, state=state, attempt=int(directory.name) if directory else None,
                         observed_utc=data.get("observed_utc"), reason=data.get("reason"),
                         started_utc=(intent or {}).get("started_utc"),
                         expected_outcome=config.get("expected_outcome"),
                         estimate_seconds=config.get("estimate_seconds"),
                         job_id=data.get("scheduler", {}).get("job_id")))
    return dict(schema=1, run_id=spec["run_id"], case=spec["case"], profile=spec["profile"],
                spec_sha256=sha_json(spec), queried_utc=stamp(),
                delivered=len(passed) == len(STAGES), stages=rows)


def preserve_failure(directory, message, *, retryable, facts=None):
    try:
        write_once(directory / "failed.json", dict(reason=message, retryable=retryable,
                                                    evidence=facts, observed_utc=stamp()))
    except FileExistsError:
        pass


def verify_and_seal(run, stage, directory, expected, spec, prior, workspace):
    result = receipt(directory, "result.json")
    if result is None:
        return False
    try:
        need(result["identity"] == expected, "Stage receipt identity mismatch")
        verify_result(stage, result, spec, prior, run, workspace=workspace)
    except (KeyError, TypeError, ValueError, OSError) as error:
        preserve_failure(directory, str(error), retryable=True)
        return False
    try:
        write_once(directory / "accepted.json", dict(result=result, sha256=sha_json(result), observed_utc=stamp()))
    except FileExistsError:
        need(receipt(directory, "accepted.json")["sha256"] == sha_json(result), "Conflicting accepted receipts")
    return True


def publish_observation(directory, observation):
    with NamedTemporaryFile(dir=directory, prefix=".observation-", delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.unlink()
        write_once(temporary, {**observation, "observed_utc": stamp()})
        os.replace(temporary, directory / "slurm-observation.json")
    finally:
        temporary.unlink(missing_ok=True)


def observe_existing(run, stage, directory, spec, prior, workspace, lookup):
    intent = receipt(directory, "intent.json")
    if not intent:
        return
    expected = intent["identity"]
    if intent["mode"] == "host":
        # A stopped controller is not proof that an adapter did not run.
        # The original adapter must have reached its own sealed result.
        if receipt(directory, "host-exit.json") == {"exit": 0}:
            verify_and_seal(run, stage, directory, expected, spec, prior, workspace)
        return
    sub = receipt(directory, "submitted.json")
    if sub is None:
        return
    need(set(sub) == {"identity", "job_id", "job_name", "owner"} and sub["identity"] == expected,
         "Slurm receipt identity mismatch")
    try:
        observation = lookup(sub)
    except (OSError, subprocess.SubprocessError, ValueError):
        observation = {"state": "RECONCILE", "reason": "Slurm lookup failed; original handle retained"}
    if observation["state"] == SUCCESS and observation["record"][3] == "0:0":
        if spec["profile"] != "smoke" and stage in {"first_step", "train", "resume", "performance"}:
            tres = observation["record"][7]
            expected_cards = spec["plan"]["cards"]
            if re.search(r"(?:^|,)gres/dcu=" + str(expected_cards) + r"(?:,|$)", tres) is None:
                preserve_failure(directory, "Original Slurm accelerator count differs from the frozen plan",
                                 retryable=False, facts=observation)
                return
        if not verify_and_seal(run, stage, directory, expected, spec, prior, workspace):
            publish_observation(directory, {"state": "RECONCILE", "reason": "Slurm completed; worker evidence unavailable"})
    elif observation["state"] in {SUCCESS, *FAILURE}:
        preserve_failure(directory, "Original Slurm step terminated without success", retryable=True, facts=observation)
    else:
        publish_observation(directory, observation)


def first_open(run, spec):
    accepted = {}
    for stage in STAGES:
        directory, state, data = attempt_state(run, stage)
        if state != "PASSED":
            return stage, directory, state, data, accepted
        result = data["result"]
        need(data["sha256"] == sha_json(result), "Accepted evidence was altered")
        need(result["identity"]["spec_sha256"] == sha_json(spec), "Accepted evidence belongs to another pipeline")
        accepted[stage] = result
    return None, None, "DELIVERED", {}, accepted


def advance(run, workspace, code, spec, *, retry=None, lookup=lookup_slurm):
    stage, previous, state, data, accepted = first_open(run, spec)
    if stage is None:
        return status(run, spec)
    if retry:
        need(state == "FAILED" and data.get("retryable"), "Retry requires original failure evidence")
        need(retry.strip() and len(retry) <= 400, "A retry must document its fix")
    if previous and not (state == "FAILED" and retry):
        if state != "FAILED":
            observe_existing(run, stage, previous, spec, accepted, workspace, lookup)
        return status(run, spec)
    config = spec["stages"][stage]
    script = relative_file(code, config["script"])
    need(script.is_file() and script.suffix == ".py" and sha_file(script) == config["sha256"],
         "Stage adapter bytes do not match the frozen plan")
    base = relative_file(run, stage, exists=False)
    base.mkdir(exist_ok=True, mode=0o700)
    sequence = 1 if previous is None else int(previous.name) + 1
    directory = base / f"{sequence:04}"
    try:
        directory.mkdir(mode=0o700)
    except FileExistsError:
        return status(run, spec)
    expected = dict(run_id=spec["run_id"], case=spec["case"], stage=stage, attempt=sequence,
                    spec_sha256=sha_json(spec), predecessor_sha256={key: sha_json(value) for key, value in accepted.items()})
    context = dict(identity=expected, profile=spec["profile"], mode=config["mode"], plan=spec["plan"], run_root=str(run),
                   shared_root=str(workspace), afs_root=str(workspace), attempt_root=str(directory), prior=accepted)
    context_path = directory / "context.json"
    write_once(context_path, context)
    write_once(directory / "intent.json", dict(identity=expected, mode=config["mode"], retry_fix=retry,
                                               adapter_sha256=config["sha256"], started_utc=stamp()))
    command = [sys.executable, "-B", "-X", "utf8", str(script), "--context", str(context_path), *config["args"]]
    try:
        with (directory / "stdout.log").open("xb") as stdout, (directory / "stderr.log").open("xb") as stderr:
            process = subprocess.run(command, cwd=code, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                     timeout=config["timeout_seconds"])
    except (OSError, subprocess.TimeoutExpired):
        # A timeout can leave a process or Slurm child. Wait for exact original receipts.
        return status(run, spec)
    if config["mode"] == "slurm":
        observe_existing(run, stage, directory, spec, accepted, workspace, lookup)
    elif process.returncode == 0:
        write_once(directory / "host-exit.json", {"exit": 0})
        if not verify_and_seal(run, stage, directory, expected, spec, accepted, workspace):
            if not (directory / "failed.json").exists():
                preserve_failure(directory, "Host adapter exited without the required result", retryable=True)
    else:
        preserve_failure(directory, f"Host stage exited {process.returncode}", retryable=True)
    return status(run, spec)


def catalog(file):
    matrix = read_json(file)
    return [dict(case=c["case"], model=c["model"], cards=c["original_cards"],
                 a100_launch_sha256=c["launch_SHA256"], stage3_accepted=c["stage3_accepted"])
            for c in matrix["cases"]]


def bind_catalog(spec, matrix_file):
    if spec["profile"] != "stage3":
        return
    need(matrix_file is not None, "Stage 3 requires the authoritative training case matrix")
    candidates = [item for item in catalog(matrix_file) if item["case"] == spec["case"]]
    need(len(candidates) == 1, "Case is absent or ambiguous in the authoritative training matrix")
    candidate, = candidates
    need((candidate["cards"], candidate["a100_launch_sha256"]) ==
         (spec["plan"]["cards"], spec["plan"]["a100_launch_sha256"]), "Frozen launch or card count differs")


def registered_specs(registry_file, workspace, matrix_file):
    need_shared_storage(workspace)
    registry = read_json(registry_file)
    need(set(registry) == {"schema", "runs"} and registry["schema"] == 1
         and isinstance(registry["runs"], list), "Unexpected pipeline registry")
    entries = []
    seen = set()
    for row in registry["runs"]:
        need(set(row) == {"spec", "sha256", "priority"} and type(row["priority"]) is int
             and digest(row["sha256"]), "Invalid registry entry")
        path = relative_file(workspace, row["spec"])
        need_shared_storage(path)
        need(sha_file(path) == row["sha256"], "Registered spec bytes changed")
        spec = spec_contract(read_json(path))
        need(spec["profile"] != "smoke" and spec["run_id"] not in seen, "Invalid or duplicate production run")
        seen.add(spec["run_id"])
        bind_catalog(spec, matrix_file)
        entries.append((row["priority"], spec))
    return [spec for _, spec in sorted(entries, key=lambda item: (-item[0], item[1]["run_id"]))]


def tick(registry_file, workspace, code, matrix_file, max_new, *, observe=True):
    """Observe original active attempts before scheduling a bounded number of ready stages."""
    reports = []
    for spec in registered_specs(registry_file, workspace, matrix_file):
        run = relative_file(workspace, spec["run_id"], exists=False)
        if run.exists():
            need(read_json(run / "pipeline.json") == {"spec": spec, "sha256": sha_json(spec)},
                 "Registry spec does not match the original run")
        current = status(run, spec)
        active = next((item for item in current["stages"] if item["state"] != "PASSED"), None)
        if observe and active and active["state"] not in {"READY", "FAILED"}:
            current = advance(run, workspace, code, spec)
        reports.append((spec, current))
    launches = 0
    updated = []
    for spec, current in reports:
        active = next((item for item in current["stages"] if item["state"] != "PASSED"), None)
        if active and active["state"] == "READY" and launches < max_new:
            current = advance(initialize(workspace, spec), workspace, code, spec)
            launches += 1
        updated.append(current)
    return dict(schema=1, queried_utc=stamp(), runs=updated)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("advance", "status", "catalog", "tick", "inventory"))
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--shared-root", "--afs-root", type=Path)
    parser.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--max-new-stages", type=int, default=1)
    parser.add_argument("--retry-fix")
    parser.add_argument("--smoke", action="store_true")
    options = parser.parse_args()
    if options.action == "catalog":
        need(options.matrix is not None, "Catalog requires the authoritative case matrix")
        value = catalog(options.matrix)
    elif options.action in {"tick", "inventory"}:
        need(options.registry and options.shared_root and not options.smoke and not options.retry_fix,
             "Production tick requires a registry and project shared-storage root")
        need(0 <= options.max_new_stages <= 8, "Expected between 0 and 8 new stages per tick")
        observe = options.action == "tick"
        value = tick(options.registry, options.shared_root.resolve(strict=True),
                     options.code_root.resolve(strict=True), options.matrix,
                     options.max_new_stages if observe else 0, observe=observe)
    else:
        need(options.spec is not None and options.shared_root is not None, "Expected a frozen spec and shared-storage root")
        spec = spec_contract(read_json(options.spec))
        bind_catalog(spec, options.matrix)
        workspace = resolve_root(options.shared_root, spec, smoke=options.smoke)
        run = relative_file(workspace, spec["run_id"], exists=False)
        if options.action == "status":
            if run.exists():
                need(read_json(run / "pipeline.json") == {"spec": spec, "sha256": sha_json(spec)},
                     "Status spec does not match the original run")
            value = status(run, spec)
        else:
            run = initialize(workspace, spec)
            value = advance(run, workspace, options.code_root.resolve(strict=True), spec, retry=options.retry_fix)
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, TypeError, KeyError, ValueError, subprocess.SubprocessError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)
