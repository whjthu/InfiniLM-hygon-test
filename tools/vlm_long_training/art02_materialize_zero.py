"""Render and execute the single ART02 train/dev data-preparation step."""

from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import os
import re
import subprocess
from time import monotonic

import art02_visual_grounding as art


HOST_PYTHON = "/usr/local/python3.12/bin/python3"
PACKAGE = "incoming/qwen-art02-visual-grounding-toolchain-v1"
OUTPUT = "results/qwen-art02-visual-grounding-input-v1"
LABEL = "qwen-art02-vg-materialize-zero-v1"
SOURCE = "a1603efb373d6ad3ec4a15ee7ce3957f510509a390a9066029f8b936c1afdcb4"
RECIPE = "c448bce9a1d3737afe454f57df7dc16f4e8121ee80291045c0bdc771f384632d"
MINUTES = 45
OWNED_PARENT = "1103606"
MEMORY_MIB = 8192
FREE_MIN_BYTES = 2 * (1 << 30)
ACCOUNTING_START = "2026-12-03T00:00:00"


def slurm(*arguments):
    result = subprocess.run(arguments, text=True, capture_output=True, check=True, timeout=15,
                            env={**os.environ, "LC_ALL": "C", "TZ": "UTC"})
    return result.stdout.splitlines()


def fields(line):
    return dict(re.findall(r"([A-Za-z0-9_]+)=([^ ]*)", line))


def art_paths(project):
    package = (project / PACKAGE).resolve(strict=True)
    worker = Path(__file__).resolve(strict=True)
    if worker.parent != package or not package.is_relative_to(project):
        raise ValueError("ART02 source must run from its frozen project package")
    art.pinned(Path(art.__file__), SOURCE)
    recipe = json.loads(art.pinned(package / "training-claim.json", RECIPE).read_bytes())
    references = recipe["source_data"]
    release = (project / references["release"]).resolve(strict=True)
    annotations = (project / references["annotations"]).resolve(strict=True)
    output = art.output_path(project / OUTPUT)
    art.disjoint(release, annotations, output)
    if not release.is_relative_to(project) or not annotations.is_relative_to(project) or not output.is_relative_to(project):
        raise ValueError("Training view assets must remain in this shared project")
    return release, annotations, output, references


def render(project, node):
    release, annotations, output, refs = art_paths(project)
    from PIL import __version__ as pillow_version

    filesystem = os.statvfs(output.parent)
    space = filesystem.f_frsize * filesystem.f_bavail
    if space < FREE_MIN_BYTES:
        raise ValueError("Shared filesystem free space is below the bounded preparation budget")
    art.pinned(release / "receipt.json", refs["receipt_sha256"])
    art.pinned(release / "manifest.jsonl", refs["manifest_sha256"])
    for split in ("train", "dev"):
        art.pinned(annotations / f"{split}.gold.jsonl", refs[f"{split}_annotation_sha256"])
    if not re.fullmatch(r"f[a-z0-9]+", node):
        raise ValueError("Expected one native project node")
    job, = slurm("scontrol", "show", "job", "-o", OWNED_PARENT)
    job = fields(job)
    if job.get("JobState") != "RUNNING" or not job["UserId"].endswith(f"({os.getuid()})"):
        raise ValueError("The current Slurm parent must be running and owned by this user")
    expiry = datetime.fromisoformat(job["EndTime"]).replace(tzinfo=timezone.utc)
    if expiry - datetime.now(timezone.utc) <= timedelta(minutes=MINUTES + 2):
        raise ValueError("The current Slurm parent cannot cover this preparation window")
    if node not in slurm("scontrol", "show", "hostnames", job["NodeList"]):
        raise ValueError("The selected node is outside the original Slurm allocation")
    active = list(map(fields, slurm("scontrol", "show", "step", "-o", OWNED_PARENT)))
    if any(entry.get("Name") == LABEL for entry in active):
        raise ValueError("The exact attempt is already visible in Slurm")
    history = slurm("sacct", "-nP", "-S", ACCOUNTING_START, "-j", OWNED_PARENT, "-o", "JobIDRaw,JobName%120")
    if any(line.split("|")[-1].strip() == LABEL for line in history):
        raise ValueError("The exact attempt already exists in Slurm accounting")
    node_info, = slurm("scontrol", "show", "node", "-o", node)
    node_fields = fields(node_info)
    if node_fields["State"] not in {"ALLOCATED", "MIXED"} or int(node_fields["FreeMem"]) < MEMORY_MIB:
        raise ValueError("Selected node has insufficient observed host memory or a non-runnable state")
    for entry in active:
        if entry.get("State") not in {"RUNNING", "PENDING", "CONFIGURING", "COMPLETING"}:
            continue
        if entry.get("StepId") in {OWNED_PARENT + ".7174", OWNED_PARENT + ".extern"} or not entry.get("NodeList"):
            continue
        if node in slurm("scontrol", "show", "hostnames", entry["NodeList"]):
            raise ValueError("A substantive original step shares the selected CPU node")
    argv = ["srun", f"--jobid={OWNED_PARENT}", "--nodes=1", "--ntasks=1", "--exact",
            f"--nodelist={node}", "--gres=none", f"--mem={MEMORY_MIB}M", f"--time={MINUTES}", "--immediate=15",
            f"--job-name={LABEL}", HOST_PYTHON, "-B", str(Path(__file__).resolve()), "worker", str(project), node]
    return {"state": "NO_SUBMISSION_RENDERED", "argv": argv, "node": node, "dcu": 0,
            "pillow": pillow_version, "filesystem_free_bytes": space, "shared_output": str(output)}


def readback(output):
    receipt_file = output / "data/data.json"
    receipt = json.loads(receipt_file.read_bytes())
    contract_file = output / "dataset-contract.json"
    contract = json.loads(contract_file.read_bytes())
    expected = {"train": 12800, "dev": 1024}
    if (receipt["rows"] != expected or receipt["groups"] != {"train": 320, "dev": 32}
            or receipt["training_test_labels_opened"] is not False
            or contract["data_manifest_sha256"] != art.digest(receipt_file)):
        raise ValueError("Derived dataset contract differs from the frozen train/dev scope")
    bindings = {}
    for row in art.rows(art.pinned(output / "data/media-sha256.jsonl", receipt["media_sha256"])):
        name = row["file"]
        if not re.fullmatch(r"[a-f0-9]{16}\.jpg", name) or name in bindings:
            raise ValueError("Derived media identities must be unique and canonical")
        image = output / "data/images" / name
        if image.is_symlink() or not image.is_file():
            raise ValueError("Expected original derived file in the train-only view")
        art.pinned(image, row["sha256"])
        bindings[name] = image
    used = set()
    for split in expected:
        seen = 0
        manifest = art.pinned(output / f"data/{split}.jsonl", receipt["jsonl_sha256"][split])
        for row in art.rows(manifest):
            image, = map(Path, row["images"])
            if image != bindings.get(image.name) or image.name in used:
                raise ValueError("A supervised row reuses an image or leaves the train/dev view")
            used.add(image.name)
            seen += 1
        if seen != expected[split]:
            raise ValueError(f"Unexpected supervised row count for {split}")
    dev = art.pinned(output / "dev-prompts.jsonl", receipt["dev_prompts_sha256"])
    if (set(bindings) != used or len(set(bindings.values())) != sum(expected.values())
            or sum(1 for _ in art.rows(dev)) != expected["dev"]):
        raise ValueError("One or more derived images or development prompts are missing")
    return {"rows": expected, "groups": receipt["groups"], "media_files": len(bindings),
            "media_bytes": sum(x.stat().st_size for x in bindings.values()), "media_manifest_sha256": receipt["media_sha256"],
            "data_manifest_sha256": art.digest(receipt_file), "dataset_contract_sha256": art.digest(contract_file),
            "dev_prompt_sha256": receipt["dev_prompts_sha256"], "test_gold_opened": False}


def worker(project, node):
    release, annotations, output, _ = art_paths(project)
    step_number = os.environ.get("SLURM_STEP_ID", "")
    if not step_number.isdecimal() or os.environ.get("SLURM_JOB_ID") != OWNED_PARENT:
        raise ValueError("Materialize only inside the admitted original numbered Slurm step")
    step_id = OWNED_PARENT + "." + step_number
    lines = list(map(fields, slurm("scontrol", "show", "step", "-o", step_id)))
    entry, = [line for line in lines if line["StepId"] == step_id]
    if (node != os.environ.get("SLURMD_NODENAME") or entry["Name"] != LABEL
            or entry["NodeList"] != node or "gres/dcu" in entry["TRES"] or "gres/gpu" in entry["TRES"]):
        raise ValueError("Actual Slurm placement, label or DCU scope differs")
    started = monotonic()
    art.prepare(release, annotations, output)
    proof = readback(output)
    proof.update({"state": "TRAIN_DEV_VIEW_WRITTEN_AND_READ_BACK", "step": step_id, "dcu": 0,
                  "node": node, "source_receipt_sha256": art.SOURCE_RECEIPT,
                  "seconds": monotonic() - started})
    art.write(output / "materialization-receipt.json", [proof])
    return proof


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("render", "worker"))
    parser.add_argument("project", type=Path)
    parser.add_argument("node")
    args = parser.parse_args()
    action = render if args.phase == "render" else worker
    print(json.dumps(action(args.project.resolve(strict=True), args.node), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
