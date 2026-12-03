"""Compare a COCO-trained MiniCPM adapter with its base on the Open Images research holdout."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import partial
import json
import os
from pathlib import Path
import random
import subprocess
import sys

from open_images_minicpm_ingestion import digest, lines, pinned, write


POLICY = "short-answer-v1"
ARMS = ("base", "adapter")


def holdout(project, claim):
    release = project / claim["release"]
    meta = json.loads(pinned(release / "receipt.json", claim["release_sha256"]).read_bytes())
    if meta["formal_training_authorized"] is not False:
        raise ValueError("Expected the frozen research release")
    evidence = {r["id"]: r for r in lines(pinned(release / "questions-evidence.jsonl", claim["evidence_sha256"]))
                if r["split"] == "test"}
    source = lines(pinned(release / "test.jsonl", claim["test_sha256"]))
    rows = []
    for r in source:
        [msg], [image] = r["messages"], r["images"]
        context = evidence[r["id"]]
        media = Path(image).resolve(strict=True)
        if (set(r) != {"id", "images", "messages"} or msg["role"] != "user" or not media.is_relative_to(project)
                or not msg["content"].startswith("<image>\n") or not msg["content"].removeprefix("<image>\n")):
            raise ValueError("Invalid answer-free research input")
        rows.append(dict(question_id=r["id"], image=str(media), image_id=context["group_id"],
                         question=msg["content"].removeprefix("<image>\n"), image_sha256=context["image_sha256"],
                         task=context["task"]))
    if (len(rows) != claim["questions"] or Counter(r["task"] for r in rows) != claim["tasks"]
            or len({r["image_id"] for r in rows}) != claim["groups"]
            or len({r["question_id"] for r in rows}) != len(evidence)):
        raise ValueError("Research holdout denominator differs")
    return sorted(rows, key=lambda r: r["question_id"])


def worker(project, claim, runtime):
    rank = int(os.environ["SLURM_PROCID"])
    if (os.environ["SLURM_JOB_ID"] != claim["parent"] or int(os.environ["SLURM_NTASKS"]) != claim["cards"]
            or not 0 <= rank < claim["cards"]):
        raise ValueError("Unexpected Slurm geometry")
    output = project / claim["output"] / f"rank-{rank:02d}"
    for key in ("HOME", "HF_HOME", "MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR", "XDG_CACHE_HOME"):
        folder = output.parent / "runtime-cache" / f"rank-{rank:02d}" / key.lower()
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(folder)
    rows = holdout(project, claim)[rank::claim["cards"]]
    runtime.generate(project / claim["run"], project / claim["training_result"],
                     project / claim["model"], output, POLICY,
                     read_holdout=lambda _: ({"output_sha256": {"test": claim["test_sha256"]}}, rows))


def normalize(text):
    return text.strip().casefold().rstrip(".!").strip()


def grade(project, claim, rows, step):
    output = project / claim["output"]
    gold = {row["id"]: row for row in lines(pinned(project / claim["release"] / "gold.private.jsonl", claim["gold_sha256"]))}
    if {r["question_id"]: r["task"] for r in rows} != {key: value["task"] for key, value in gold.items()}:
        raise ValueError("Blind label identity or task differs")
    scores = {arm: {} for arm in ARMS}
    evidence = {}
    for rank in range(claim["cards"]):
        folder = output / f"rank-{rank:02d}"
        path = folder / "predictions.json"
        native = json.loads(path.read_bytes())
        expected = [r["question_id"] for r in rows[rank::claim["cards"]]]
        if (native["heldout_sha256"] != claim["test_sha256"] or native["slurm"] != step
                or native["planned"] != len(expected) or native["policy"] != POLICY):
            raise ValueError("Prediction receipt differs from this blind subset")
        for arm in ARMS:
            file = native["arms"][arm]
            predictions = lines(pinned(folder / f"{arm}.jsonl", file["sha256"]))
            if [p["question_id"] for p in predictions] != expected:
                raise ValueError("Predictions do not match the frozen sequence")
            counts = Counter(p["status"] for p in predictions)
            if (not set(counts) <= {"failed", "scored"}
                    or native["counters"][arm] != {"completed": counts["scored"], "failed": counts["failed"]}):
                raise ValueError("Prediction statuses differ from the native receipt")
            for p in predictions:
                key = p["question_id"]
                scores[arm][key] = {"failed": p["status"] == "failed", "correct": p["status"] == "scored"
                                   and normalize(p["answer"]) == normalize(gold[key]["answer"])}
        evidence[str(rank)] = digest(path)
    tasks = {}
    for task in (*claim["tasks"], "all"):
        selected = [r for r in rows if task == "all" or r["task"] == task]
        ids = [r["question_id"] for r in selected]
        bins = defaultdict(lambda: [0, 0])
        for row in selected:
            key = row["question_id"]
            value = bins[row["image_id"]]
            value[0] += scores["adapter"][key]["correct"] - scores["base"][key]["correct"]
            value[1] += 1
        rng = random.Random(20261203)
        groups = list(bins.values())
        estimates = []
        for _ in range(4000):
            picked = rng.choices(groups, k=len(groups))
            estimates.append(sum(x for x, _ in picked) / sum(n for _, n in picked))
        estimates.sort()
        arms = {a: {k: sum(scores[a][i][k] for i in ids) for k in ("correct", "failed")} for a in ARMS}
        for a in ARMS:
            arms[a]["accuracy"] = arms[a]["correct"] / len(ids)
        tasks[task] = dict(questions=len(ids), image_groups=len(groups), arms=arms,
                           paired_interval_95=[estimates[100], estimates[3899]])
    write(output / "per-question.json", scores)
    write(output / "result.json", dict(slurm=step, original_training=claim["training_step"], tasks=tasks,
                                       receipts=evidence, per_question_sha256=digest(output / "per-question.json"),
                                       data_scope="research evaluation", optimizer_updates=0))


def submit(project, home, claim, runtime):
    from dispatch_domain_training_batch import admit, command
    from minicpm import validate, wait_for_successful_step

    for file, sha in claim["source_files"].items():
        pinned(home / file, sha)
    run = project / claim["run"]
    training = json.loads(pinned(project / claim["training_result"], claim["training_result_sha256"]).read_bytes())
    if training["slurm"] != claim["training_step"] or training["actual_optimizer_updates"] != 400:
        raise ValueError("Unexpected training terminal result")
    wait_for_successful_step(claim["training_step"])
    for name, sha in claim["checkpoint_files"].items():
        pinned(Path(training["checkpoint"]) / name, sha)
    for name, sha in claim["runtime_pins"].items():
        pinned(project / claim["runtime_source"] / "tools" / name, sha)
    training_data = json.loads(pinned(run / "dataset/receipt.json", claim["training_data_sha256"]).read_bytes())
    coco = project / claim["coco_release"]
    manifest = lines(pinned(coco / "manifest.jsonl", training_data["manifest_sha256"]))
    coco_hashes = {val["sha256"] for val in manifest}
    rows = holdout(project, claim)
    if coco_hashes & {row["image_sha256"] for row in rows}:
        raise ValueError("Research holdout media overlaps the frozen COCO release")
    prior = command("sacct", "-nP", "-S", "2026-12-03T00:00:00", "-j", claim["parent"], "-o", "JobIDRaw,JobName%100")
    if any(row.split("|")[-1] == claim["label"] for row in prior.splitlines()):
        raise ValueError("A prior job already has this exact scope")
    admit(home, dict(claim, cards=8 * len(claim["nodes"])))
    output = project / claim["output"]
    output.mkdir(mode=0o700)
    assets = validate(json.loads(pinned(project / claim["recipe"], claim["recipe_sha256"]).read_bytes()))["assets"]
    count = claim["cards"]
    args = ["srun", f"--jobid={claim['parent']}", f"--nodes={count}", f"--ntasks={count}", "--ntasks-per-node=1",
            "--gres=dcu:1", "--exact", "--exclusive", "--mem=64000M", "--immediate=30", "--kill-on-bad-exit=0",
            f"--time={claim['minutes']}", f"--nodelist={','.join(claim['nodes'])}", f"--job-name={claim['label']}"]
    argv = [*args, *runtime.evaluation_container(project, output, assets,
                                                ["python3", "-B", str(Path(__file__)), "worker", str(project), str(home)])]
    write(output / "intent.json", dict(argv=argv, test_sha256=claim["test_sha256"], overlap=0, questions=len(rows)))
    subprocess.run(argv, check=True)
    step, = {json.loads((output / f"rank-{rank:02d}/predictions.json").read_bytes())["slurm"] for rank in range(count)}
    wait_for_successful_step(step, claim["label"])
    grade(project, claim, rows, step)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("worker", "submit"))
    parser.add_argument("project", type=Path)
    parser.add_argument("home", type=Path)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    claim = json.loads((args.home / "claim.json").read_bytes())
    source = project / claim["runtime_source"] / "tools"
    sys.path[0:0] = [str(source / "gen_long_training"), str(source)]
    import minicpm_eval as runtime

    if args.action == "worker":
        worker(project, claim, runtime)
    else:
        submit(project, args.home, claim, runtime)


if __name__ == "__main__":
    main()
