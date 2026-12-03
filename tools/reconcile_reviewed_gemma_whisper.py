"""Reconcile reviewed Gemma and Whisper jobs with the existing workbench registry."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from cluster_workbench_training import details, register
from collect_cluster_workbench_slurm import fields, read
from dispatch_domain_training_batch import digest
from publish_training_queue import publish
from run_reviewed_gemma_whisper import native
from slurm_training_refill import board_projection, requested_layout


def load(path):
    return json.loads(path.read_bytes())


def bind_whisper(project, home, case, row, native_row):
    index = case["labels"].index(row["label"])
    arm = ("release6k", "release20k")[index]
    root = project / case["output"] / arm / "attempts" / row["step"]
    intent = load(root / "intent.json")
    if (intent["step"] != row["step"] or intent["arm"] != arm or intent["stop"] != case["steps"]
            or intent["dose_receipt_sha256"] != case["inputs_sha256"]):
        raise ValueError("Whisper attempt does not bind its exact original step and sampler")
    manifest = dict(schema=1, title=f"Whisper · {'6,000' if index == 0 else '20,000'} 条语音",
                    model="Whisper large-v3-turbo", method=f"等剂量 LoRA · 顺序臂 {index + 1}/2，6k 后运行 20k",
                    dataset=dict(name="LibriSpeech", version=arm, train=6000 if index == 0 else 20000, dev=512, test=512,
                                 manifest=str(Path(case["dose"]).parent / (arm + ".jsonl")),
                                 sha256=intent["sampler_sha256"]),
                    metrics=dict(path="loss.jsonl", format="jsonl", step_field="global_step"),
                    script=str(Path(case["prior_plan"]).parent / "whisper_matched_train.py"),
                    repo_script="tools/vlm_long_training/whisper_matched_train.py", target_steps=case["steps"])
    path = root / "workbench.json"
    if path.is_file():
        if load(path) != manifest:
            raise ValueError("Existing attempt manifest differs")
    else:
        publish(path, manifest)
    relative = root.relative_to(project).as_posix()
    start = native_row["StartTime"]
    binding = project / ".workbench-training" / (row["step"] + ".json")
    archive = None
    if binding.is_file():
        previous = load(binding)
        if previous["started"] != start:
            if (previous["step"], previous["job_name"], previous["run_dir"]) != (row["step"], row["label"], relative):
                raise ValueError("Existing binding belongs to a different job")
            old_local = datetime.fromisoformat(previous["started"])
            current_utc = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
            if old_local.tzinfo is not None or old_local.replace(tzinfo=ZoneInfo("Asia/Shanghai")) != current_utc:
                raise ValueError("The old timestamp is not the same start in Beijing time")
            archived = home / "prior-board-bindings"
            archived.mkdir(exist_ok=True)
            archive = archived / f'{row["step"]}-{digest(binding)}.json'
            if archive.exists():
                raise ValueError("Reconcile the previous binding repair before replacing it")
            binding.rename(archive)
    try:
        register(project, relative, row["step"], row["label"], start, run_id=case["id"],
                 attempt=index+1, role="train", run_title="Whisper · LibriSpeech 6k/20k 顺序等剂量对照")
    except Exception:
        if archive and not binding.exists():
            archive.rename(binding)
        raise
    proof = details(project, relative)
    return dict(arm=arm, order=index+1, metrics=proof.get("metricPath") or proof["metrics"]["path"],
                target_steps=case["steps"], started_utc=start, prior_binding=str(archive.relative_to(project)) if archive else None)


def reconcile(project, home, spec):
    control = project / "control/training-submission-queue"
    active, observed, jobs = [], {}, {}
    stamp = datetime.now(timezone.utc).isoformat()
    with (control / ".publisher-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for key in ("gemma", "whisper"):
            case = spec[key]
            matches = native(case)
            if not matches:
                continue
            jobs[case["id"]] = dict(case, priority=1)
            observed[case["id"]] = {"status": "NATIVE_OBSERVED", "native": matches[-1]}
            for item in matches:
                entry = dict(id=case["id"], **item, requested_cards=case["cards"], **requested_layout(case))
                if item["state"] == "RUNNING":
                    candidates = (fields(line) for line in read("scontrol", "show", "step", "-o", item["step"]))
                    rows = [row for row in candidates if row.get("StepId") == item["step"]]
                    if len(rows) != 1 or rows[0]["Name"] != item["label"]:
                        raise ValueError("Native Slurm step changed during reconciliation")
                    step = rows[0]
                    if key == "whisper":
                        try:
                            entry.update(bind_whisper(project, home, case, item, step))
                        except FileNotFoundError:
                            entry["binding"] = "Waiting for the original attempt directory"
                active.append(entry)
        path = control / "latest.json"
        snapshot = dict(observed_at=stamp, entries=observed)
        board = board_projection(load(path), dict(jobs=jobs), snapshot)
        if observed:
            publish(path, board)
        pending_arms = [name for name in spec["whisper"]["labels"] if not any(x["label"] == name for x in active)]
        report = dict(observed_at=stamp, actual=active, pending_whisper_arms=pending_arms,
                      formal_ready_requested_nodes=sum(row.get("requested_nodes", 0) for row in board["entries"]
                                                      if row["state"] == "ready" and row.get("kind") == "training"))
        publish(home / "native-board-binding.json", report)
    return report


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("project", "home", "claim"):
        p.add_argument(name, type=Path)
    p.add_argument("sha256")
    args = p.parse_args()
    if digest(args.claim) != args.sha256:
        raise ValueError("Reviewed launch claim changed")
    print(json.dumps(reconcile(args.project, args.home, load(args.claim)), ensure_ascii=False))


if __name__ == "__main__":
    main()
