"""Verify coverage in an existing terminal regional OCR attempt and record missing IDs."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from qwen_textocr_eval import ARMS, digest, emit, pin, prompts


def complete_rows(path, expected):
    records = {}
    torn_bytes = 0
    checksum = sha256()
    if not path.is_file():
        return records, None, torn_bytes
    with path.open("rb") as stream:
        for line in stream:
            checksum.update(line)
            if not line.endswith(b"\n"):
                torn_bytes = len(line)
                break
            value = json.loads(line)
            identifier = value["id"]
            if identifier not in expected or identifier in records:
                raise ValueError(f"Unexpected or duplicate prediction at {path}")
            records[identifier] = value["finish_reason"]
    return records, checksum.hexdigest(), torn_bytes


def terminal_accounting(step, parent, label):
    if not re.fullmatch(re.escape(parent) + r"\.[0-9]+", step):
        raise ValueError("Expected one exact Slurm step")
    command = ["sacct", "-nP", "-j", step, "-o", "JobIDRaw,State,ExitCode,Elapsed,JobName%100"]
    result = subprocess.check_output(command, text=True, timeout=20)
    row, = (line.split("|") for line in result.splitlines() if line.startswith(step + "|"))
    if row[-1] != label or row[1].split()[0] not in {"COMPLETED", "TIMEOUT", "CANCELLED", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "DEADLINE"}:
        raise ValueError(f"Original step has no matching terminal accounting: {row}")
    return row


def audit(project, claim, step):
    accounting = terminal_accounting(step, claim["parent"], claim["label"])
    directory = project / claim["output"]
    intent_path = directory / "intent.json"
    intent = json.loads(intent_path.read_bytes())
    if (intent["training_step"] != claim["training_step"] or intent["prompt_sha256"] != claim["prompts_sha256"]
            or intent["nodes"] != claim["nodes"] or intent["regions"] != claim["regions"]):
        raise ValueError("Original intent differs from the coverage claim")
    manifest = prompts(project, claim)
    by_group = {}
    for identifier in manifest:
        group = identifier.split(":")[0]
        by_group.setdefault(group, set()).add(identifier)
    groups = sorted(by_group)
    ranks = len(claim["nodes"]) * 8
    totals = {arm: Counter() for arm in ARMS}
    missing = {arm: [] for arm in ARMS}
    sources, devices = [], set()
    for rank in range(ranks):
        expected = set().union(*(by_group[group] for group in groups[rank::ranks]))
        part = directory / f"rank-{rank:04d}"
        receipt_path = part / "receipt.json"
        receipt = json.loads(receipt_path.read_bytes()) if receipt_path.is_file() else None
        if receipt is not None:
            device = (receipt["host"], receipt["pci"])
            if (receipt["slurm"] != step or receipt["rank"] != rank or receipt["questions"] != len(expected)
                    or receipt["prompt_sha256"] != claim["prompts_sha256"]
                    or device[0] not in claim["nodes"] or device in devices):
                raise ValueError(f"Rank {rank} receipt or physical device differs")
            devices.add(device)
        arm_sources = {}
        for arm in ARMS:
            records, checksum, torn = complete_rows(part / f"{arm}.jsonl", expected)
            if receipt is not None and (checksum != receipt["files"][arm] or set(records) != expected or torn):
                raise ValueError(f"Rank {rank} sealed {arm} predictions differ from its receipt")
            totals[arm].update(records.values())
            missing[arm].extend(sorted(expected.difference(records)))
            arm_sources[arm] = {"complete_rows": len(records), "sha256": checksum, "torn_tail_bytes": torn}
        sources.append({"rank": rank, "planned": len(expected), "files": arm_sources,
                        "receipt_sha256": digest(receipt_path) if receipt else None})
    for arm in ARMS:
        if sum(totals[arm].values()) + len(missing[arm]) != len(manifest):
            raise ValueError(f"Original {arm} denominator does not reconcile")
    result = directory / "result.json"
    result_summary = None
    if result.is_file():
        stored = json.loads(result.read_bytes())
        if (accounting[1:3] != ["COMPLETED", "0:0"] or len(devices) != ranks
                or stored["slurm"] != step or stored["regions"] != len(manifest)
                or stored["prompt_sha256"] != claim["prompts_sha256"] or any(missing.values())):
            raise ValueError("An original result exists but terminal accounting or coverage differs")
        result_summary = {k: stored[k] for k in ("f1_delta", "delta_ci95", "primary_gate_pass")}
        result_summary["sha256"] = digest(result)
    return dict(accounting=accounting, original_intent_sha256=digest(intent_path),
                training_step=claim["training_step"], prompts_sha256=claim["prompts_sha256"],
                image_groups=len(groups), planned_per_arm=len(manifest), planned_ranks=ranks,
                finished_rank_receipts=len(devices), missing=missing, sources=sources,
                finish_reason_counts={arm: dict(totals[arm]) for arm in ARMS}, result=result_summary)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "claim", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("step")
    parser.add_argument("--claim-sha256", required=True)
    args = parser.parse_args()
    claim = json.loads(pin(args.claim, args.claim_sha256).read_bytes())
    project = args.project.resolve(strict=True)
    output = args.output.resolve()
    if not output.is_relative_to(project) or output.is_relative_to(project / claim["output"]):
        raise ValueError("Coverage output must be a separate file on project shared storage")
    report = audit(project, claim, args.step)
    emit(output, report)
    compact = {k: report[k] for k in ("accounting", "original_intent_sha256", "image_groups", "planned_per_arm",
                                     "planned_ranks", "finished_rank_receipts", "finish_reason_counts", "result")}
    compact.update(missing={arm: len(ids) for arm, ids in report["missing"].items()},
                   output=output.relative_to(project).as_posix(), output_sha256=digest(output))
    print(json.dumps(compact))


if __name__ == "__main__":
    main()
