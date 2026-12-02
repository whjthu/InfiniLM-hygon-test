"""Prepare native MiniCPM long-run training and matched evaluation from a frozen batch."""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys

import dataset
import minicpm
from minicpm_eval import ANNOTATIONS_SHA256, holdout, official_evaluator
from textvqa_numeric import build


TOOLS = Path(__file__).resolve().parents[1]


def stage(name, description, command, *outputs):
    return dict(name=name, does=description, command=command, entry=command[2], outputs=list(outputs))


def prepare(root, source, source_sha256, annotations, case):
    run = root / case["run"]
    if not run.resolve().is_relative_to(root):
        raise ValueError("Training output escapes the shared project")
    run.mkdir(mode=0o700)
    data = build(source, run, source_sha256, profile=case["profile"], minimum_rows=case["rows"])
    if data["rows"] != case["rows"] or data["groups"] != case["groups"]:
        raise ValueError("Dataset coverage differs from the declared batch")
    receipt_path = run / "dataset/receipt.json"
    receipt_sha = dataset.file_hash(receipt_path)
    config = {key: case[key] for key in ("parent", "nodes", "steps", "save_steps", "minutes", "port")}
    config["assets"] = minicpm.default_assets(root)
    config["data_contract"] = dict(receipt_sha256=receipt_sha, minimum_rows=case["rows"],
                                   minimum_training_groups=case["groups"]["train"])
    config = minicpm.validate(config)
    official_evaluator(Path(config["assets"]["framework"]))
    _, rows = holdout(run)
    if len(rows) != case["rows"]["test"]:
        raise ValueError("The evaluation set differs from the frozen coverage")
    recipe = run / "recipe.json"
    dataset.write(recipe, config)

    train = run / "train"
    entry = [sys.executable, "-B", str(Path(minicpm.__file__).resolve())]
    common = [str(recipe), str(run), str(train), str(root)]
    pins = ["--config-sha256", dataset.file_hash(recipe), "--code-sha256", dataset.file_hash(Path(minicpm.__file__)),
            "--dataset-code-sha256", dataset.file_hash(Path(dataset.__file__)), "--progress-sha256",
            dataset.file_hash(TOOLS / "gen_long_training/minicpm_progress.py")]
    preflight = [*entry, "preflight", *common, str(run / "preflight.json"), *pins]
    subprocess.run(preflight, check=True, timeout=60, stdout=subprocess.DEVNULL)
    plan = dict(schema=1, stages=[
        stage("preflight", "Validate the shared model runtime and fixed dataset", preflight, "preflight.json"),
        stage("train", "Train the domain LoRA and verify the original numbered step and checkpoint",
              [*entry, "launch", *common, str(train / "result.json"), *pins], "train/result.json", "train/loss.jsonl"),
        stage("evaluate", "Reload the adapter and score every frozen holdout item against the base",
              [sys.executable, "-B", str(TOOLS / "gen_long_training/minicpm_eval.py"), "launch", str(run), str(root),
               str(recipe), str(train / "result.json"), str(annotations), str(run / "eval"), "--parent", case["parent"],
               "--node", case["nodes"][0], "--minutes", str(case["evaluation_minutes"]), "--policy", "raw"], "eval/result.json"),
    ])
    plan_path = run / "plan.json"
    dataset.write(plan_path, plan)
    result = dict(id=case["id"], rows=data["rows"], groups=data["groups"], dataset_sha256=receipt_sha,
                  preflight_sha256=dataset.file_hash(run / "preflight.json"), plan_sha256=dataset.file_hash(plan_path),
                  parent=case["parent"], nodes=case["nodes"], steps=case["steps"], cards=8 * len(case["nodes"]),
                  command=[sys.executable, "-B", str(TOOLS / "run_training_flow.py"), str(run), str(plan_path)])
    dataset.write(run / "prepare-receipt.json", result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("batch", type=Path)
    args = parser.parse_args()
    root = args.project.resolve(strict=True)
    batch = json.loads(args.batch.read_bytes())
    source = root / batch["source"]
    annotations = root / batch["annotations"]
    if dataset.file_hash(annotations) != ANNOTATIONS_SHA256:
        raise ValueError("Official validation annotations differ")
    slots = [node for case in batch["jobs"] for node in case["nodes"]]
    if len(slots) != len(set(slots)):
        raise ValueError("Batch training placements overlap")
    results = []
    for case in batch["jobs"]:
        try:
            row = prepare(root, source, batch["source_receipt_sha256"], annotations, case)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            row = {"id": case["id"], "error": str(error)}
        results.append(row)
    print(json.dumps(results, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
