"""Bind completed Qwen long-run weights to the pre-registered regional and retention evaluations."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess


def digest(path):
    value = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def pinned(project, evidence):
    path = (project / evidence["path"]).resolve(strict=True)
    if not path.is_relative_to(project) or digest(path) != evidence["sha256"]:
        raise ValueError(f"Frozen endpoint input differs: {path.name}")
    return path


def last_update(path):
    with path.open("rb") as stream:
        stream.seek(0, 2)
        offset = max(0, stream.tell() - 65536)
        stream.seek(offset)
        if offset:
            stream.readline()
        values = [json.loads(line) for line in stream if line.endswith(b"\n")]
    return max((row["global_step"] for row in values if type(row.get("global_step")) is int), default=None)


def verify(project, claim):
    schedule = claim["training"]
    run = project / schedule["run"]
    for record in claim["pins"].values():
        pinned(project, record)
    submission = json.loads(pinned(project, claim["pins"]["train_submission"]).read_bytes())
    intent = json.loads(pinned(project, claim["pins"]["train_intent"]).read_bytes())
    if submission["step"] != schedule["step"] or intent["data_manifest_sha256"] != claim["pins"]["data_manifest"]["sha256"]:
        raise ValueError("Original launch is not bound to this data")
    native = subprocess.check_output(["sacct", "-nP", "-j", schedule["step"],
                                     "-o", "JobIDRaw,State,ExitCode,Elapsed,JobName%100"], text=True, timeout=20)
    rows = [line.split("|") for line in native.splitlines() if line.startswith(schedule["step"] + "|")]
    record, = rows
    if record[-1] != schedule["label"]:
        raise ValueError("Original Slurm training label differs")
    value = dict(observed_at=datetime.now(timezone.utc).isoformat(), native=record, source_step=schedule["step"],
                 planned_updates=schedule["updates"], last_logged_update=last_update(run / "loss.jsonl"),
                 plans={"regional": claim["regional"], "retention": claim["retention"]},
                 baseline_and_holdout_hashes_verified=True, ready=False)
    if record[1] in {"RUNNING", "PENDING", "COMPLETING"}:
        return dict(value, state="WAITING_ORIGINAL_TRAINING")
    if record[1:3] != ["COMPLETED", "0:0"]:
        return dict(value, state="ORIGINAL_TRAINING_UNSUCCESSFUL")
    terminal = run / "train-result.json"
    if not terminal.is_file():
        return dict(value, state="WAITING_FINAL_RECEIPT")
    result = json.loads(terminal.read_bytes())
    cp = (run / "model-output" / f"checkpoint-{schedule['updates']}").resolve(strict=True)
    if (result["slurm"] != schedule["step"] or result["step"] != schedule["updates"]
            or Path(result["checkpoint"]).resolve(strict=True) != cp
            or json.loads((cp / "trainer_state.json").read_bytes())["global_step"] != schedule["updates"]):
        raise ValueError("Final training receipt, optimizer step or checkpoint differs")
    files = {name: digest(cp / name) for name in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json")}
    expected = result.get("checkpoint_sha256", {})
    if isinstance(expected, dict) and any(files[name] != expected[name] for name in files if name in expected):
        raise ValueError("Final checkpoint digest differs from the source training receipt")
    return dict(value, state="ENDPOINT_BOUND", ready=True, train_result_sha256=digest(terminal),
                checkpoint=cp.relative_to(project).as_posix(), checkpoint_sha256=files)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("claim", type=Path)
    parser.add_argument("--write-ready", type=Path)
    args = parser.parse_args()
    root = args.project.resolve(strict=True)
    result = verify(root, json.loads(args.claim.read_bytes()))
    if args.write_ready and result["ready"]:
        if not args.write_ready.resolve().is_relative_to(root):
            raise ValueError("Binding receipt must remain on project shared storage")
        with args.write_ready.open("x", encoding="utf-8", newline="\n") as target:
            json.dump(result, target, indent=2, allow_nan=False)
            target.write("\n")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
