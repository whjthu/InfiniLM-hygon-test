"""Check and stage the exact Gemma VizWiz schedule qualification without submitting Slurm."""

from argparse import ArgumentParser
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

from audio_release_preflight import checksum, pinned, under


def fields(row):
    return dict(token.split("=", 1) for token in row.split() if "=" in token)


def placement(case, project):
    def slurm(*args):
        return subprocess.check_output(args, text=True, timeout=18).splitlines()

    parent, selected = case["parent"], set(case["nodes"])
    job = fields(slurm("scontrol", "show", "job", "-o", parent)[0])
    if job["JobState"] != "RUNNING" or not selected <= set(slurm("scontrol", "show", "hostnames", job["NodeList"])):
        raise ValueError("The exact nodes are outside the active parent job")
    held = set()
    for authority in case["node_hold_snapshots"]:
        hold = json.loads(under(project, authority).read_bytes())
        if hold["state"] != "RELEASED_BY_USER":
            held.update(hold["nodes"])
    if held & selected:
        raise ValueError("A reserved node appears in the proposed roster")
    devices = [fields(row) for row in slurm("scontrol", "show", "node", "-o", ",".join(case["nodes"]))]
    if {node["NodeName"] for node in devices if node["State"] in {"MIXED", "ALLOCATED"}
            and "dcu:Hygon:8" in node["Gres"]} != selected:
        raise ValueError("Eight active typed DCU resources per node are required")
    for line in slurm("scontrol", "show", "step", "-o", parent):
        step = fields(line)
        tres = dict(item.split("=", 1) for item in step.get("TRES", "").split(",") if "=" in item)
        if (step.get("State") in {"RUNNING", "PENDING", "COMPLETING", "CONFIGURING"}
                and int(tres.get("gres/dcu", "0")) > 0 and step.get("NodeList") not in {None, "(null)"}
                and selected & set(slurm("scontrol", "show", "hostnames", step["NodeList"]))):
            raise ValueError(f"An active real GPU step overlaps this scope: {step['StepId']}")
    steps = slurm("sacct", "-nP", "--duplicates", "-S", case["accounting_start"], "-j", parent,
                  "-o", "JobIDRaw,State,ExitCode,JobName%100")
    if any(line.split("|")[-1].strip() == case["label"] for line in steps):
        raise ValueError("Original scheduled label exists; reconcile it before considering a new intent")
    return {"parent": parent, "nodes": case["nodes"], "parent_end": job["EndTime"], "cards": 64}


def check(project, case):
    if (case["horizon"], case["validation_updates"], case["checkpoint_interval"]) != (768, 2, 96) or len(
            set(case["nodes"])) != 8 or case["label"] != "vlm-" + Path(case["output"]).name:
        raise ValueError("Only the exact eight-node two-update 768-step schedule is authorized")
    for binding in (case["rights"], case["blind"], case["release"], case["runtime"]):
        pinned(under(project, binding["path"]), binding["sha256"])
    approval = json.loads(under(project, case["rights"]["path"]).read_bytes())
    if (approval.get("data_use_allowed_for_768_updates") is not True or
            approval.get("public_release_or_general_training_authorized") is not False or
            approval.get("train_release_receipt_sha256") != case["release"]["sha256"] or
            any(approval.get(f"{split}_manifest_sha256") != case["data_pins"][f"{split}.jsonl"]
                for split in ("train", "dev"))):
        raise ValueError("Internal research approval does not bind both training inputs")
    blind = json.loads(under(project, case["blind"]["path"]).read_bytes())
    if (blind.get("evaluation_only") is not True or blind["counts"]["test"]["groups"] != 256
            or blind["balance"] != {"answerable": 128, "unanswerable": 128}):
        raise ValueError("The independent confirmation release must remain evaluation-only")
    data = under(project, case["data_root"])
    for member, pin in case["data_pins"].items():
        pinned(under(data, member), pin)
    ready = json.loads((data / "data.json").read_bytes())
    if ready["rows"] != {"train": 24000, "dev": 1024}:
        raise ValueError("Published 12,000-photo training and 512-photo development rows differ")
    for path, pin in case["source_pins"].items():
        pinned(under(project, path), pin)
    run = (project / case["output"]).resolve()
    if not run.is_relative_to(project) or run.exists():
        raise ValueError("Output namespace is not fresh")
    roster = placement(case, project)
    argv = [sys.executable, "-B", str(under(project, case["entry"])), "train", "gemma", str(run),
            str(project), str(under(project, case["runtime"]["path"])), case["parent"], ",".join(case["nodes"]),
            "768", str(case["minutes"]), str(case["port"]), case["lr"], "96", "2"]
    return data, run, {"command": argv, "roster": roster, "validation_updates": 2, "scheduler_horizon": 768,
                       "production_training_ready": False, "gpu_step_submitted": False}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "stage"))
    p.add_argument("project", type=Path)
    p.add_argument("claim", type=Path)
    p.add_argument("--claim-sha256", required=True)
    args = p.parse_args()
    project = args.project.resolve(strict=True)
    case = json.loads(pinned(under(project, args.claim), args.claim_sha256).read_bytes())
    original, run, witness = check(project, case)
    if args.action == "stage":
        with TemporaryDirectory(prefix=".gemma-horizon768-", dir=run.parent) as folder:
            fresh = Path(folder) / "data"
            fresh.mkdir()
            for name, pin in case["data_pins"].items():
                copyfile(original / name, fresh / name)
                pinned(fresh / name, pin)
            run.mkdir(mode=0o700)
            fresh.rename(run / "data")
    print(json.dumps({**witness, "staged": args.action == "stage", "data_receipt_sha256": checksum(original / "data.json")},
                     ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
