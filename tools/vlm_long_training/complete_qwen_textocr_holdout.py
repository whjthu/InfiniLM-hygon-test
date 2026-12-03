"""Run only the missing regional OCR predictions and score the intact paired holdout."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from os import environ
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time

from audit_qwen_textocr_region_coverage import terminal_accounting
from qwen_textocr_eval import (
    ARMS, digest, emit, frozen_checkpoint, load_engine, pin, placement, prompts, rank_config, read,
    worker_device, write_predictions,
)
from textocr_score import read_index, report


def frozen_inputs(project, c):
    original = read(pin(project / c["original_claim"]["path"], c["original_claim"]["sha256"]))
    coverage = read(pin(project / c["coverage"]["path"], c["coverage"]["sha256"]))
    runtime = read(pin(project / c["runtime"]["path"], c["runtime"]["sha256"]))
    missing = coverage["missing"]["adapter"]
    if (coverage["accounting"] != c["original_accounting"] or coverage["missing"]["base"]
            or len(missing) != c["missing_count"] or len(set(missing)) != len(missing)
            or coverage["prompts_sha256"] != original["prompts_sha256"]
            or coverage["training_step"] != original["training_step"]
            or original["regions"] != c["planned_per_arm"] or original["max_new_tokens"] != c["max_new_tokens"]):
        raise ValueError("Original attempt, generation budget or missing set differs")
    return original, runtime, coverage


def preserved_predictions(project, original, coverage, all_ids):
    directory = project / original["output"]
    pin(directory / "intent.json", coverage["original_intent_sha256"])
    merged = {arm: {} for arm in ARMS}
    ranks = coverage["sources"]
    if [row["rank"] for row in ranks] != list(range(coverage["planned_ranks"])):
        raise ValueError("Original shard sequence differs")
    for row in ranks:
        part = directory / f"rank-{row['rank']:04d}"
        if row["receipt_sha256"]:
            pin(part / "receipt.json", row["receipt_sha256"])
        for arm, pinned in row["files"].items():
            path = part / f"{arm}.jsonl"
            if pinned["sha256"] is None:
                if path.exists() or pinned["complete_rows"]:
                    raise ValueError("A previously absent original file appeared")
                continue
            blob = path.read_bytes()
            if sha256(blob).hexdigest() != pinned["sha256"]:
                raise ValueError("Original prediction bytes changed")
            parts = blob.split(b"\n")
            if len(parts[-1]) != pinned["torn_tail_bytes"] or len(parts) - 1 != pinned["complete_rows"]:
                raise ValueError("Original file boundaries differ")
            for line in parts[:-1]:
                prediction = json.loads(line)
                identifier = prediction["id"]
                if identifier not in all_ids or identifier in merged[arm]:
                    raise ValueError("Original prediction identifier is not unique and in scope")
                merged[arm][identifier] = prediction
    for arm in ARMS:
        if set(all_ids).difference(merged[arm]) != set(coverage["missing"][arm]):
            raise ValueError("Original predictions and frozen missing set do not partition the holdout")
    return merged


def run_worker(project, c):
    from swift.infer_engine import AdapterRequest

    original, runtime, coverage = frozen_inputs(project, c)
    rank, local, world, out = rank_config(project, c)
    device, pci = worker_device(local, runtime)
    cp = frozen_checkpoint(project, original)
    prompt_path = project / original["data"] / "blind/dev-inputs.jsonl"
    inputs = read_index(pin(prompt_path, original["prompts_sha256"]))
    assigned = sorted(coverage["missing"]["adapter"])[rank::world]
    if not assigned or not set(assigned) <= inputs.keys():
        raise ValueError("This device has no valid missing regions")
    engine, config = load_engine(project / original["model"], device, original["max_new_tokens"])
    adapter = AdapterRequest(name="textocr_eval", path=str(cp))
    predictions = out / "adapter.jsonl"
    emit(out / "started.json", {"rank": rank, "planned": len(assigned), "hostname": socket.gethostname().split(".")[0]})
    write_predictions(predictions, [inputs[key] for key in assigned], engine, config, adapter)
    emit(out / "receipt.json", {"slurm": c["parent"] + "." + environ["SLURM_STEP_ID"], "rank": rank,
                              "host": socket.gethostname().split(".")[0], "pci": pci, "planned": len(assigned),
                              "coverage_sha256": c["coverage"]["sha256"], "predictions_sha256": digest(predictions)})


def grade(project, c, original, coverage, all_ids):
    destination = project / c["output"]
    worker_count = c["cards"]
    missing = sorted(coverage["missing"]["adapter"])
    restored, steps, devices, receipts = {}, set(), set(), {}
    for rank in range(worker_count):
        part = destination / f"rank-{rank:04d}"
        path = part / "receipt.json"
        receipt = read(path)
        device = (receipt["host"], receipt["pci"])
        assigned = set(missing[rank::worker_count])
        if (receipt["rank"] != rank or receipt["planned"] != len(assigned) or device in devices
                or receipt["host"] not in c["nodes"] or receipt["coverage_sha256"] != c["coverage"]["sha256"]):
            raise ValueError(f"Completion receipt differs for rank {rank}")
        rows = read_index(pin(part / "adapter.jsonl", receipt["predictions_sha256"]))
        if set(rows) != assigned or restored.keys() & rows.keys():
            raise ValueError(f"Completion output must equal the exact missing subset for rank {rank}")
        restored.update(rows)
        devices.add(device)
        steps.add(receipt["slurm"])
        receipts[str(rank)] = digest(path)
    step, = steps
    deadline = time.monotonic() + 45
    while True:
        try:
            accounting = terminal_accounting(step, c["parent"], c["label"])
            break
        except ValueError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(2)
    if accounting[1:3] != ["COMPLETED", "0:0"]:
        raise ValueError(f"New step failed: {accounting}")
    merged = preserved_predictions(project, original, coverage, all_ids)
    if merged["adapter"].keys() & restored.keys():
        raise ValueError("Completion would replace a frozen original prediction")
    merged["adapter"].update(restored)
    gold = read_index(pin(project / original["data"] / "blind/dev-gold.jsonl", original["gold_sha256"]))
    if any(set(x) != set(all_ids) for x in (gold, merged["base"], merged["adapter"])):
        raise ValueError("All three arms must cover the full frozen set")
    outcome = report(gold, merged["base"], merged["adapter"])
    result = dict(outcome, slurm=step, native_accounting=accounting, original_accounting=coverage["accounting"],
                  coverage_sha256=c["coverage"]["sha256"], original_prompt_sha256=original["prompts_sha256"],
                  gold_sha256=original["gold_sha256"], restored_rows=len(restored),
                  original_base_rows=len(merged["base"]), original_adapter_rows=len(merged["adapter"]) - len(restored),
                  completion_rank_receipts=receipts, use="diagnostic")
    emit(destination / "result.json", result)


def submit(project, home, c):
    from dispatch_domain_training_batch import admit, command

    for path, checksum in c["source_files"].items():
        pin(home / path, checksum)
    original, runtime, coverage = frozen_inputs(project, c)
    if terminal_accounting(c["original_accounting"][0], original["parent"], original["label"]) != c["original_accounting"]:
        raise ValueError("Original terminal accounting changed")
    all_ids = prompts(project, original).keys()
    preserved_predictions(project, original, coverage, all_ids)
    frozen_checkpoint(project, original)
    for name, checksum in original["model_pins"].items():
        pin(project / original["model"] / name, checksum)
    prior = command("sacct", "-nP", "-S", c["accounting_start"], "-j", c["parent"], "-o", "JobIDRaw,JobName%100")
    if any(row.split("|")[-1].strip() == c["label"] for row in prior.splitlines()):
        raise ValueError("A previous submission already has this completion scope")
    admit(home, c)
    placement(c)
    destination = project / c["output"]
    destination.mkdir(mode=0o700)
    binds = [f"{project}:{project}:ro", f"{destination}:{destination}:rw", "/opt/hyhal:/opt/hyhal:ro"]
    binds += [f"{src}:{dst}:ro" for src, dst in runtime["bind_ro"].items()]
    env = ["PYTHONPATH="+":".join(runtime["pythonpath"]), "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1",
           "PYTHONNOUSERSITE=1", "OMP_NUM_THREADS=1"]
    run = ["env", *env, "python3", "-B", str(Path(__file__).resolve()), "worker", str(project), str(home)]
    shell = "set -e; source /opt/dtk/env.sh; exec " + shlex.join(run)
    nodes = c["nodes"]
    args = ["srun", f"--jobid={c['parent']}", f"--job-name={c['label']}", "--exact", "--exclusive",
            "--immediate=30", f"--nodes={len(nodes)}", f"--nodelist={','.join(nodes)}", f"--ntasks={c['cards']}",
            "--ntasks-per-node=8", "--gres=dcu:8", "--mem=224000M", "--kill-on-bad-exit=0", f"--time={c['minutes']}",
            runtime["apptainer"], "exec", "--rocm", "--no-home", "--bind", ",".join(binds),
            runtime["container"], "/bin/bash", "-c", shell]
    emit(destination / "intent.json", {"argv": args, "original_accounting": coverage["accounting"],
                                       "missing": c["missing_count"], "coverage_sha256": c["coverage"]["sha256"],
                                       "launched_at": datetime.now(timezone.utc).isoformat()})
    subprocess.run(args, check=True)
    grade(project, c, original, coverage, all_ids)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("submit", "worker"))
    parser.add_argument("project", type=Path)
    parser.add_argument("home", type=Path)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    c = read(args.home / "claim.json")
    if args.action == "submit":
        submit(project, args.home, c)
    else:
        run_worker(project, c)


if __name__ == "__main__":
    main()
