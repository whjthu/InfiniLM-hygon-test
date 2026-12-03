"""Evaluate a jointly trained MiniCPM adapter on its six frozen COCO tasks."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
import json
import os
from pathlib import Path
import re
import subprocess

import dataset
import minicpm_eval as runtime
from coco_object_questions import EXTENDED_PROMPTS, PROMPTS
from minicpm import validate, wait_for_successful_step
from minicpm_coco_eval import normal, numeric_count
from training_pipeline_contracts import need_shared_storage


TASKS = tuple(sorted(PROMPTS | EXTENDED_PROMPTS))
POLICY = "short-answer-v1"


def read(path):
    return json.loads(path.read_bytes())


def load_holdout(run, release, expected):
    ready = read(dataset.pinned(run, "dataset/receipt.json", expected))
    if ready["model"] != "minicpm" or set(ready["sources"]) != set(TASKS):
        raise ValueError("Joint COCO dataset identity differs")
    manifest = dataset.pinned(release, "manifest.jsonl", ready["manifest_sha256"])
    photos = {row["official_image_id"]: row for row in dataset.read_manifest(manifest) if row["split"] == "test"}
    rows = {task: [] for task in TASKS}
    seen = set()
    test = dataset.pinned(run, ready["outputs"]["test"], ready["output_sha256"]["test"])
    for item in dataset.read_manifest(test):
        key = item["id"]
        task, group, index = key.split(":")
        image_id = int(group)
        [image] = item["images"]
        [message] = item["messages"]
        photo = photos[image_id]
        question = message["content"].removeprefix("<image>\n")
        if (set(item) != {"id", "images", "messages"} or task not in rows or key in seen
                or key != f"{task}:{image_id}:{int(index)}" or int(index) < 0
                or message["role"] != "user" or question == message["content"] or not question):
            raise ValueError("Invalid joint holdout question")
        if Path(image).resolve(strict=True) != dataset.inside(release, photo["file"]):
            raise ValueError("Image differs from the frozen release")
        rows[task].append(dict(question_id=key, image=image, image_id=image_id,
                               image_sha256=photo["sha256"], question=question))
        seen.add(key)
    frozen = {key: val["test"] for key, val in ready["task_rows"].items()}
    if ({key: len(values) for key, values in rows.items()} != frozen
            or len(seen) != ready["rows"]["test"]
            or len({row["image_id"] for values in rows.values() for row in values}) != ready["groups"]["test"]):
        raise ValueError("Merged holdout counts differ")
    return ready, rows


def task_holdout(run, release, expected, task):
    ready, rows = load_holdout(run, release, expected)
    return ready, rows[task]


def outcome(task, gold, answer):
    if task == "count":
        return numeric_count(answer) == numeric_count(gold) if numeric_count(gold) is not None else False
    return answer == gold


def reference_receipts(args, ready, rows, model):
    if (args.reference_result is None) != (args.reference_sha is None):
        raise ValueError("Reference reuse requires the exact prior result and SHA")
    if args.reference_result is None:
        return None
    result_path = args.reference_result.resolve(strict=True)
    previous = read(dataset.pinned(result_path.parent, result_path.name, args.reference_sha))
    if (previous["policy"] != POLICY or set(previous["tasks"]) != set(rows)
            or previous["questions"] != ready["rows"]["test"]
            or previous["image_groups"] != ready["groups"]["test"]
            or previous["original_training"] == args.training_step):
        raise ValueError("Prior completed comparison does not match the held-out cohort")
    receipts = {}
    for task, group in rows.items():
        home = result_path.parent / task
        manifest = read(dataset.pinned(home, "predictions.json", previous["tasks"][task]["predictions_manifest_sha256"]))
        if (manifest["slurm"] != previous["slurm"] or manifest["policy"] != POLICY
                or manifest["model"] != model or manifest["heldout_sha256"] != ready["output_sha256"]["test"]
                or manifest["planned"] != len(group) or set(manifest["arms"]) != set(runtime.ARMS)):
            raise ValueError(f"Prior prediction receipt differs: {task}")
        for pin in manifest["arms"].values():
            dataset.pinned(home, pin["path"], pin["sha256"])
        receipts[task] = home, manifest
    return previous, receipts


def score_arm(home, manifest, arm, ids, task, gold):
    pin = manifest["arms"][arm]
    predictions = dataset.read_manifest(dataset.pinned(home, pin["path"], pin["sha256"]))
    if [p["question_id"] for p in predictions] != ids:
        raise ValueError(f"Prediction ordering differs: {task}/{arm}")
    statuses = Counter(p["status"] for p in predictions)
    failed = statuses["failed"]
    if (set(statuses) - {"scored", "failed"}
            or manifest["counters"][arm] != dict(completed=statuses["scored"], failed=failed)):
        raise ValueError(f"Prediction failure counts differ: {task}/{arm}")
    correct = sum(p["status"] == "scored" and outcome(task, gold[p["question_id"]], normal(p["answer"]))
                  for p in predictions)
    return dict(correct=correct, failures=failed, accuracy=correct / len(ids))


def score(args, ready, rows, step, reference=None):
    labels = dataset.read_manifest(dataset.pinned(args.run, "dataset/blind-labels.jsonl", args.gold_sha))
    by_id = {row["id"]: row for row in labels}
    expected = {row["question_id"]: (task, row["image_id"]) for task, group in rows.items() for row in group}
    if (len(by_id) != len(labels) or set(by_id) != set(expected)
            or any((r["task"], r["group"]) != expected[key] for key, r in by_id.items())):
        raise ValueError("Gold identity, coverage or group differs")
    summaries = {}
    arm_names = ("base", "reference_adapter", "adapter") if reference else runtime.ARMS
    for task, group in rows.items():
        home = args.output / task
        manifest = read(home / "predictions.json")
        ids = [row["question_id"] for row in group]
        if (manifest["slurm"] != step or manifest["heldout_sha256"] != ready["output_sha256"]["test"]
                or manifest["policy"] != POLICY or manifest["planned"] != len(ids)
                or set(manifest["arms"]) != ({"adapter"} if reference else set(runtime.ARMS))):
            raise ValueError(f"Prediction receipt differs: {task}")
        gold = {key: normal(by_id[key]["answer"]) for key in ids}
        if task == "count" and any(numeric_count(answer) is None for answer in gold.values()):
            raise ValueError("Invalid count gold")
        arms = {arm: score_arm(home, manifest, arm, ids, task, gold) for arm in manifest["arms"]}
        if reference:
            earlier_home, earlier = reference[1][task]
            for name, arm in (("base", "base"), ("reference_adapter", "adapter")):
                arms[name] = score_arm(earlier_home, earlier, arm, ids, task, gold)
                if arms[name] != reference[0]["tasks"][task]["arms"][arm]:
                    raise ValueError(f"Prior score did not reproduce: {task}/{arm}")
        summaries[task] = dict(questions=len(ids), images=len({r["image_id"] for r in group}), arms=arms,
                               accuracy_delta=arms["adapter"]["accuracy"] - arms["base"]["accuracy"],
                               predictions_manifest_sha256=dataset.file_hash(home / "predictions.json"))
    macros = {arm: sum(s["arms"][arm]["accuracy"] for s in summaries.values()) / len(summaries)
              for arm in arm_names}
    result = dict(slurm=step, original_training=args.training_step, questions=ready["rows"]["test"],
                image_groups=ready["groups"]["test"], policy=POLICY, tasks=summaries, macro_accuracy=macros,
                micro_accuracy={arm: sum(s["arms"][arm]["correct"] for s in summaries.values()) / ready["rows"]["test"]
                                for arm in arm_names})
    if reference:
        result.update(reference_evaluation=reference[0]["slurm"], reference_training=reference[0]["original_training"],
                      reference_result_sha256=args.reference_sha,
                      macro_gain_over_reference=macros["adapter"] - macros["reference_adapter"])
    return result


def worker(args):
    rank = int(os.environ["SLURM_PROCID"])
    if int(os.environ["SLURM_NTASKS"]) != len(TASKS) or not 0 <= rank < len(TASKS):
        raise ValueError("Expected a distinct Slurm rank for each task")
    task = TASKS[rank]
    root = args.output / "runtime-cache" / task
    for key in ("HOME", "HF_HOME", "MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR", "XDG_CACHE_HOME"):
        path = root / key.lower()
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    runtime.generate(args.run, args.training_result, args.model, args.output / task, POLICY,
                     read_holdout=partial(task_holdout, release=args.release, expected=args.dataset_sha, task=task),
                     arms=("adapter",) if args.adapter_only else runtime.ARMS)


def submit(args):
    project = args.project.resolve(strict=True)
    for path in (args.run, args.release, args.output, args.training_result, args.recipe, Path(__file__)):
        if not path.resolve().is_relative_to(project):
            raise ValueError("Evaluation must remain in the shared project")
    if args.reference_result and not args.reference_result.resolve(strict=True).is_relative_to(project):
        raise ValueError("The reference evaluation must remain in the shared project")
    if (len(args.nodes) != len(TASKS) or len(set(args.nodes)) != len(TASKS)
            or not all(re.fullmatch(r"[a-z][a-z0-9-]+", n) for n in args.nodes)
            or not args.parent.isdecimal() or not re.fullmatch(r"minicpm-joint-eval-[a-z0-9-]+", args.label)
            or not 1 <= args.minutes <= 240):
        raise ValueError("Invalid Slurm scope")
    config = validate(read(args.recipe))
    train = read(args.training_result)
    if (train["slurm"] != args.training_step or train["actual_optimizer_updates"] != config["steps"]
            or train["data_receipt_sha256"] != args.dataset_sha or train["config_sha256"] != dataset.file_hash(args.recipe)
            or train["base_model"] != config["assets"]["model"]):
        raise ValueError("Training result differs from the frozen recipe")
    wait_for_successful_step(args.training_step)
    ready, rows = load_holdout(args.run, args.release, args.dataset_sha)
    if ready["blind_gold_sha256"] != args.gold_sha:
        raise ValueError("Frozen gold differs")
    dataset.pinned(args.run, "dataset/blind-labels.jsonl", args.gold_sha)
    reference = reference_receipts(args, ready, rows, train["base_model"])
    job, = map(runtime.fields, runtime.read("scontrol", "show", "job", "-o", args.parent))
    nodes = set(args.nodes)
    if (job["JobState"] != "RUNNING" or nodes & runtime.user_held_nodes(project)
            or not nodes <= set(runtime.read("scontrol", "show", "hostnames", job["NodeList"]))):
        raise ValueError("Requested nodes are unavailable in the owned parent")
    for line in runtime.read("scontrol", "show", "step", "-o", args.parent):
        step = runtime.fields(line)
        if step.get("Name") == args.label:
            raise ValueError("Existing evaluation label")
        if (step.get("State") in {"RUNNING", "PENDING", "COMPLETING", "TIMEOUT"}
                and "gres/dcu=" in step.get("TRES", "")
                and nodes.intersection(runtime.read("scontrol", "show", "hostnames", step["NodeList"]))):
            raise ValueError("Requested nodes overlap an active GPU step")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    dataset.write(args.output / "intent.json", dict(label=args.label, nodes=args.nodes, tasks=TASKS, training_step=args.training_step,
                  test_sha256=ready["output_sha256"]["test"], questions=ready["rows"]["test"],
                  reference_result_sha256=args.reference_sha))
    assets = config["assets"]
    command = ["python3", "-B", str(Path(__file__).resolve()), "worker", str(args.run), str(args.release),
               str(args.output), "--training-result", str(args.training_result), "--model", assets["model"],
               "--dataset-sha", args.dataset_sha]
    if reference:
        command.append("--adapter-only")
    count = len(TASKS)
    argv = ["srun", f"--jobid={args.parent}", f"--nodes={count}", f"--ntasks={count}", "--ntasks-per-node=1",
            "--gres=dcu:1", "--exact", "--exclusive", "--mem=64000M", "--immediate=60", "--kill-on-bad-exit=0",
            f"--time={args.minutes}", f"--nodelist={','.join(args.nodes)}", f"--job-name={args.label}"]
    subprocess.run([*argv, *runtime.evaluation_container(project, args.output, assets, command)], check=True)
    steps = {read(args.output / task / "predictions.json")["slurm"] for task in TASKS}
    step, = steps
    wait_for_successful_step(step, args.label)
    dataset.write(args.output / "result.json", score(args, ready, rows, step, reference))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("worker", "submit"))
    for name in ("run", "release", "output"):
        p.add_argument(name, type=Path)
    for name in ("project", "recipe", "training-result", "model"):
        p.add_argument("--" + name, type=Path)
    for name in ("dataset-sha", "gold-sha", "parent", "label", "training-step"):
        p.add_argument("--" + name)
    p.add_argument("--nodes", nargs="+")
    p.add_argument("--adapter-only", action="store_true")
    p.add_argument("--reference-result", type=Path)
    p.add_argument("--reference-sha")
    p.add_argument("--minutes", type=int, default=90)
    args = p.parse_args()
    for path in (args.run, args.release):
        need_shared_storage(path.resolve(strict=True))
    (worker if args.action == "worker" else submit)(args)


if __name__ == "__main__":
    main()
