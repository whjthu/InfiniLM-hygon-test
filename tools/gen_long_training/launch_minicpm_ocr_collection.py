"""Submit, account for and gather a frozen MiniCPM OCR collection."""

from argparse import ArgumentParser
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import subprocess
import sys

import dataset
from minicpm_eval import evaluation_container
from minicpm_ocr_candidates import gather, read_plan


def launch(project, home, claim):
    from dispatch_domain_training_batch import admit, command, write_once
    from minicpm import validate

    root = project / claim["source"]
    plan, prompts = read_plan(root, claim["plan_sha256"])
    if (len(prompts) != claim["prompts"] or plan["shards"] != len(claim["nodes"])
            or plan["prompts_sha256"] != claim["prompts_sha256"]
            or plan["truth_sha256"] != claim["truth_sha256"] or plan["formal_training_authorized"] is not False):
        raise ValueError("The immutable OCR scope does not match the collection claim")
    for name, digest in claim["source_files"].items():
        dataset.pinned(home, name, digest)
    recipe = dataset.pinned(project, claim["runtime_recipe"], claim["runtime_recipe_sha256"])
    assets = validate(json.loads(recipe.read_bytes()))["assets"]
    model = Path(assets["model"])
    parent = claim["parent"]
    prefix = claim["label_prefix"]
    attempts = [root / f"verified-native-shard-{index}" for index in range(plan["shards"])]
    merged = root / "verified-native-review"
    with (home / ".dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        history = command("sacct", "-nP", "-S", claim["accounting_start"], "-j", parent,
                          "-o", "JobIDRaw,State,JobName%100").splitlines()
        native = [row for row in history if row.split("|")[-1].startswith(prefix + "-s")]
        if (home / "intent.json").exists() or native or any(path.exists() for path in attempts):
            if all((path / "receipt.json").is_file() for path in attempts):
                if not merged.exists():
                    gather(root, claim["plan_sha256"], model, attempts, merged)
                return {"state": "REVIEW_CANDIDATES", "receipt_sha256": dataset.file_hash(merged / "receipt.json"),
                        "native": native}
            return {"state": "RECONCILE_ORIGINAL", "native": native}
        admit(home, {"parent": parent, "nodes": claim["nodes"], "cards": 8 * len(attempts)})
        write_once(home / "intent.json", {"parent": parent, "nodes": claim["nodes"], "labels": [f"{prefix}-s{i}" for i in range(len(attempts))],
                                         "plan_sha256": claim["plan_sha256"], "cards": len(attempts)})
        workers = []
        with ExitStack() as streams:
            for shard, (node, output) in enumerate(zip(claim["nodes"], attempts, strict=True)):
                runner = Path(__file__).with_name("minicpm_ocr_candidates.py")
                args = ["python3", "-B", str(runner), "predict", str(root), str(model), str(output),
                        "--plan-sha256", claim["plan_sha256"], "--shard", str(shard)]
                runtime = evaluation_container(project, root / f"cache-native-{shard}", assets, args)
                srun = ["srun", f"--jobid={parent}", "--nodes=1", "--ntasks=1", "--gres=dcu:1", "--exact", "--immediate=30",
                        f"--time={claim['minutes']}", "--mem=64000M", f"--nodelist={node}", f"--job-name={prefix}-s{shard}"]
                log = streams.enter_context((home / f"shard-{shard}.log").open("xb"))
                workers.append(subprocess.Popen([*srun, *runtime], cwd=project, stdin=subprocess.DEVNULL,
                                                stdout=log, stderr=subprocess.STDOUT))
            exits = [worker.wait() for worker in workers]
        write_once(home / "process-exits.json", {"exits": exits})
        if any(exits):
            return {"state": "NATIVE_FAILURE", "exits": exits}
        gather(root, claim["plan_sha256"], model, attempts, merged)
        return {"state": "REVIEW_CANDIDATES", "receipt_sha256": dataset.file_hash(merged / "receipt.json")}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "home", "claim"):
        parser.add_argument(name, type=Path)
    parser.add_argument("claim_sha256")
    args = parser.parse_args()
    if dataset.file_hash(args.claim) != args.claim_sha256:
        raise ValueError("The frozen OCR collection claim changed")
    report = launch(args.project.resolve(strict=True), args.home.resolve(strict=True), json.loads(args.claim.read_bytes()))
    print(json.dumps(report, allow_nan=False), flush=True)
    return 2 if report["state"] == "NATIVE_FAILURE" else 0


if __name__ == "__main__":
    sys.exit(main())
