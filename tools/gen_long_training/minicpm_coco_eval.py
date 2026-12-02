"""Paired MiniCPM evaluation on the frozen COCO picture-question releases."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
import json
from pathlib import Path
import random
import re
import subprocess

import dataset
from coco_object_questions import EXTENDED_PROMPTS, PROMPTS
import minicpm_eval
from minicpm import validate, wait_for_successful_step
from training_pipeline_contracts import need_shared_storage


PAIR_TASKS = {
    PROMPTS["relation"]: (r'Where is the center of the "([^"]+)" relative to the "([^"]+)"\?',
                          {"left": "right", "right": "left", "above": "below", "below": "above"}),
    EXTENDED_PROMPTS["compare_count"]: (
        r'Are there more or fewer "([^"]+)" objects than "([^"]+)" objects in the image\?',
        {"more": "fewer", "fewer": "more", "equal": "equal"}),
}


def holdout(run, release):
    ready = json.loads((run / "dataset/receipt.json").read_bytes())
    if ready["dataset_name"] not in {*PAIR_TASKS, PROMPTS["size"], PROMPTS["count"]}:
        raise ValueError("Expected a COCO object-question dataset")
    dataset.pinned(release, "receipt.json", ready["source_release_receipt_sha256"])
    manifest = dataset.pinned(release, "manifest.jsonl", ready["manifest_sha256"])
    photos = {row["official_image_id"]: row for row in dataset.read_manifest(manifest) if row["split"] == "test"}
    rows = []
    test = dataset.pinned(run, ready["outputs"]["test"], ready["output_sha256"]["test"])
    for item in dataset.read_manifest(test):
        ident = item["id"]
        group, index = map(int, ident.split(":"))
        [image] = item["images"]
        [message] = item["messages"]
        question = message["content"].removeprefix("<image>\n")
        if (set(item) != {"id", "images", "messages"} or ident != f"{group}:{index}" or index < 0
                or message["role"] != "user" or question == message["content"]):
            raise ValueError("Invalid answer-free COCO question")
        photo = photos[group]
        if (release / photo["file"]).resolve() != Path(image).resolve(strict=True):
            raise ValueError("Question image differs from official release")
        rows.append(dict(question_id=ident, image=image, image_id=group, question=question,
                         image_sha256=photo["sha256"]))
    if (not rows or len(rows) != ready["rows"]["test"] or len({r["question_id"] for r in rows}) != len(rows)
            or len({r["image_id"] for r in rows}) != ready["groups"]["test"]):
        raise ValueError("Holdout coverage mismatch")
    return ready, rows


def normal(value):
    return str(value).strip().casefold().rstrip(".!").strip()


def numeric_count(value):
    return int(value) if re.fullmatch(r"[0-9]{1,9}", value) else None


def inverse_pairs(rows, pattern):
    pairs = []
    by_objects = {}
    for row in rows:
        match = re.match(pattern, row["question"])
        if not match:
            raise ValueError("Malformed paired-object prompt")
        first, second = match.groups()
        group, ident = row["image_id"], row["question_id"]
        if (group, first, second) in by_objects:
            raise ValueError("Duplicate paired-object prompt")
        other = by_objects.get((group, second, first))
        if other is not None:
            pairs.append((other, ident))
        by_objects[group, first, second] = ident
    if len(pairs) * 2 != len(rows):
        raise ValueError("Incomplete inverse-pair coverage")
    return pairs


def score(run, release, output):
    ready, rows = holdout(run, release)
    ids = [r["question_id"] for r in rows]
    source = dataset.pinned(run, "dataset/blind-labels.jsonl", ready["blind_gold_sha256"])
    raw_gold = dataset.read_manifest(source)
    if [(r["id"], r["group"]) for r in raw_gold] != [(r["question_id"], r["image_id"]) for r in rows]:
        raise ValueError("Gold order or groups differ from questions")
    gold = {r["id"]: normal(r["answer"]) for r in raw_gold}
    receipt = json.loads((output / "predictions.json").read_bytes())
    if (receipt["heldout_sha256"] != ready["output_sha256"]["test"] or receipt["planned"] != len(rows)
            or set(receipt["arms"]) != set(minicpm_eval.ARMS) or receipt["policy"] != "short-answer-v1"):
        raise ValueError("Prediction receipt differs from the frozen holdout")
    task = ready["dataset_name"]
    count_task = task == PROMPTS["count"]
    if count_task and any(numeric_count(answer) is None for answer in gold.values()):
        raise ValueError("Counting labels must be nonnegative integers")
    pattern, opposite = PAIR_TASKS.get(task, (None, {}))
    pairs = inverse_pairs(rows, pattern) if pattern else ()
    if pattern and (not set(gold.values()) <= opposite.keys() or any(opposite[gold[a]] != gold[b] for a, b in pairs)):
        raise ValueError("Inverse gold labels disagree")
    labels = Counter(gold.values())
    by_arm, correctness = {}, {}
    for arm in minicpm_eval.ARMS:
        pin = receipt["arms"][arm]
        predicted = dataset.read_manifest(dataset.pinned(output, pin["path"], pin["sha256"]))
        if [p["question_id"] for p in predicted] != ids or any(p["status"] not in {"scored", "failed"} for p in predicted):
            raise ValueError("Prediction coverage differs from the holdout")
        answers = {p["question_id"]: normal(p["answer"]) for p in predicted if p["status"] == "scored"}
        failed = len(ids) - len(answers)
        if receipt["counters"][arm] != dict(completed=len(answers), failed=failed):
            raise ValueError("Prediction counters disagree")
        if count_task:
            parsed = {q: numeric_count(answer) for q, answer in answers.items()}
            absolute_errors = {q: abs(value - int(gold[q])) for q, value in parsed.items() if value is not None}
            correctness[arm] = {q: int(absolute_errors.get(q) == 0) for q in ids}
        else:
            correctness[arm] = {q: int(answers.get(q) == gold[q]) for q in ids}
        hits = Counter(gold[q] for q in ids if correctness[arm][q])
        summary = dict(failures=failed, correct=sum(hits.values()), accuracy=sum(hits.values()) / len(ids))
        if count_task:
            summary.update(numeric_answers=len(absolute_errors), invalid_numeric_answers=len(answers) - len(absolute_errors),
                           numeric_mae=sum(absolute_errors.values()) / len(absolute_errors) if absolute_errors else None)
        if pattern:
            inverse = sum(answers.get(a) in opposite and opposite[answers[a]] == answers.get(b) for a, b in pairs)
            rates = {label: hits[label] / n for label, n in sorted(labels.items())}
            label_field = "per_direction" if task == PROMPTS["relation"] else "per_class_recall"
            summary[label_field] = rates
            summary.update(macro_accuracy=sum(rates.values()) / len(rates),
                           inverse_pairs=len(pairs), inverse_consistent=inverse, inverse_rate=inverse / len(pairs))
            if task == EXTENDED_PROMPTS["compare_count"]:
                summary["out_of_label_answers"] = sum(answer not in opposite for answer in answers.values())
        by_arm[arm] = summary
    group_results = {}
    for row in rows:
        q = row["question_id"]
        group_results.setdefault(row["image_id"], []).append(correctness["adapter"][q] - correctness["base"][q])
    bins = [(sum(v), len(v)) for v in group_results.values()]
    rng = random.Random(20261203)
    estimates = []
    for _ in range(4000):
        diffs, counts = zip(*rng.choices(bins, k=len(bins)))
        estimates.append(sum(diffs) / sum(counts))
    estimates.sort()
    result = dict(slurm=receipt["slurm"], n=len(rows), image_groups=ready["groups"]["test"],
                dataset=ready["dataset_name"], policy=receipt["policy"], arms=by_arm,
                exact_accuracy_delta=by_arm["adapter"]["accuracy"] - by_arm["base"]["accuracy"],
                paired_image_bootstrap_95=[estimates[100], estimates[3899]])
    if task == EXTENDED_PROMPTS["compare_count"]:
        result.update(gold_label_counts=dict(labels), always_equal_accuracy=labels["equal"] / len(ids))
    return result


def submit(spec):
    project = spec.project.resolve(strict=True)
    paths = (spec.run, spec.release, spec.output, spec.recipe, Path(__file__))
    if spec.training_result is not None:
        paths = (*paths, spec.training_result)
    if not all(p.resolve().is_relative_to(project) for p in paths):
        raise ValueError("Inputs and output must remain in the shared project")
    if not (spec.parent.isdecimal() and re.fullmatch(r"[a-z][a-z0-9-]+", spec.node)
            and re.fullmatch(r"minicpm-coco-eval-[a-z0-9-]+", spec.label) and 1 <= spec.minutes <= 240):
        raise ValueError("Invalid evaluation placement")
    config = validate(json.loads(spec.recipe.read_bytes()))
    partial = spec.saved_step is not None
    if partial:
        accepted = timed_out_checkpoint(spec, config)
    else:
        accepted = json.loads(spec.training_result.read_bytes())
        if (accepted["slurm"] != spec.training_step or config["steps"] != accepted["actual_optimizer_updates"]
                or dataset.file_hash(spec.recipe) != accepted["config_sha256"]):
            raise ValueError("Original train result or recipe differs")
        wait_for_successful_step(spec.training_step)
    ready, rows = holdout(spec.run, spec.release)
    if (accepted["data_receipt_sha256"] != dataset.file_hash(spec.run / "dataset/receipt.json")
            or ready["blind_gold_sha256"] != spec.gold_sha256):
        raise ValueError("Original data or gold identity differs")
    dataset.pinned(spec.run, "dataset/blind-labels.jsonl", spec.gold_sha256)
    job = minicpm_eval.fields(minicpm_eval.read("scontrol", "show", "job", "-o", spec.parent)[0])
    if job["JobState"] != "RUNNING" or spec.node in minicpm_eval.user_held_nodes(project):
        raise ValueError("Node is unavailable or reserved")
    if spec.node not in minicpm_eval.read("scontrol", "show", "hostnames", job["NodeList"]):
        raise ValueError("Node is outside the original allocation")
    for line in minicpm_eval.read("scontrol", "show", "step", "-o", spec.parent):
        step = minicpm_eval.fields(line)
        if step.get("Name") == spec.label:
            raise ValueError("Existing evaluation label")
        if step.get("State") in {"RUNNING", "PENDING", "COMPLETING", "TIMEOUT"} and "gres/dcu=" in step.get("TRES", ""):
            if spec.node in minicpm_eval.read("scontrol", "show", "hostnames", step["NodeList"]):
                raise ValueError("Node overlaps an active or unresolved GPU step")
    spec.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    origin = spec.training_result
    if partial:
        origin = spec.output / "saved-checkpoint-admission.json"
        dataset.write(origin, accepted)
    dataset.write(spec.output / "intent.json", dict(label=spec.label, parent=spec.parent, node=spec.node,
                  training_step=spec.training_step, heldout=ready["output_sha256"]["test"], questions=len(rows)))
    assets = config["assets"]
    command = ["python3", "-B", str(Path(__file__).resolve()), "worker", str(spec.run), str(spec.release),
               str(spec.output / "predictions"), "--training-result", str(origin), "--model", assets["model"]]
    argv = ["srun", f"--jobid={spec.parent}", "--nodes=1", "--ntasks=1", "--gres=dcu:1", "--exclusive", "--exact",
            "--mem=64000M", "--immediate=60", "--kill-on-bad-exit=1", f"--time={spec.minutes}",
            f"--nodelist={spec.node}", f"--job-name={spec.label}"]
    subprocess.run([*argv, *minicpm_eval.evaluation_container(project, spec.output, assets, command)], check=True)
    predictions = spec.output / "predictions"
    step = json.loads((predictions / "predictions.json").read_bytes())["slurm"]
    wait_for_successful_step(step, spec.label)
    result = score(spec.run, spec.release, predictions)
    if partial:
        result["source_training"] = {k: accepted[k] for k in ("slurm", "original_state", "saved_step", "planned_steps")}
    dataset.write(spec.output / "result.json", result)


def timed_out_checkpoint(spec, config):
    train = spec.run / "train"
    intent = json.loads((train / "launch-intent.json").read_bytes())
    submission = json.loads((train / "submission.json").read_bytes())
    recipe_sha = dataset.file_hash(spec.recipe)
    if (submission["step"] != spec.training_step or config["steps"] != intent["steps"]
            or config["save_steps"] != intent["save_steps"] or recipe_sha != intent["config_sha256"]
            or not 0 < spec.saved_step < config["steps"] or spec.saved_step % config["save_steps"]):
        raise ValueError("Saved checkpoint is outside the original trained scope")
    rows = [line.split("|")[:4] for line in minicpm_eval.read(
        "sacct", "-nP", "-j", spec.training_step, "-o", "JobIDRaw,State,Start,JobName%100")
        if line.startswith(spec.training_step + "|")]
    if rows != [[spec.training_step, "TIMEOUT", submission["started"], intent["label"]]]:
        raise ValueError("Expected the original timed-out training step")
    checkpoint = (train / "model" / f"checkpoint-{spec.saved_step}").resolve(strict=True)
    if not checkpoint.is_relative_to(train.resolve(strict=True)):
        raise ValueError("Checkpoint is outside the original run")
    if json.loads((checkpoint / "trainer_state.json").read_bytes())["global_step"] != spec.saved_step:
        raise ValueError("Actual checkpoint step differs")
    expected = {"adapter_config.json": spec.adapter_config_sha256, "adapter_model.safetensors": spec.adapter_weights_sha256}
    for name, pin in expected.items():
        dataset.pinned(checkpoint, name, pin)
    return dict(slurm=spec.training_step, original_state="TIMEOUT", saved_step=spec.saved_step, planned_steps=config["steps"],
                checkpoint=str(checkpoint), checkpoint_sha256=expected, config_sha256=recipe_sha,
                base_model=str(Path(config["assets"]["model"]).resolve(strict=True)), data_receipt_sha256=intent["data_receipt_sha256"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("worker", "score", "submit"))
    for arg in ("run", "release", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--training-result", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--saved-step", type=int)
    parser.add_argument("--adapter-config-sha256")
    parser.add_argument("--adapter-weights-sha256")
    for name in ("project", "recipe"):
        parser.add_argument("--" + name, type=Path)
    for name in ("parent", "node", "label", "training-step", "gold-sha256"):
        parser.add_argument("--" + name)
    parser.add_argument("--minutes", type=int, default=90)
    spec = parser.parse_args()
    for path in (spec.run, spec.release):
        need_shared_storage(path.resolve(strict=True))
    if spec.action == "worker":
        if spec.training_result is None or spec.model is None:
            parser.error("worker needs --training-result and --model")
        minicpm_eval.generate(spec.run, spec.training_result, spec.model, spec.output, "short-answer-v1",
                              read_holdout=partial(holdout, release=spec.release))
    elif spec.action == "submit":
        if any(getattr(spec, name) is None for name in
               ("project", "recipe", "parent", "node", "label", "training_step", "gold_sha256")):
            parser.error("submit needs the exact runtime, training identity, gold pin and Slurm scope")
        if spec.saved_step is None and spec.training_result is None:
            parser.error("submit needs the verified training result or an explicit saved checkpoint step")
        if spec.saved_step is not None and (spec.training_result is not None or not
                                          all((spec.adapter_config_sha256, spec.adapter_weights_sha256))):
            parser.error("Partial checkpoints require exact adapter pins and no successful training receipt")
        submit(spec)
    else:
        if (spec.output / "result.json").exists():
            raise FileExistsError("Evaluation is already scored")
        result = score(spec.run, spec.release, spec.output)
        dataset.write(spec.output / "result.json", result)
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
