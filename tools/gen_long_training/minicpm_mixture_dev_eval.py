"""Score matching intermediate MiniCPM checkpoints using only their common development split."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

from open_images_minicpm_ingestion import digest, lines, pinned, write


POLICY = "short-answer-v1"
PREFIXES = {
    "Are there more or fewer ": "compare_count", "How many objects of category ": "count",
    "Which horizontal third contains ": "frame_position", "Is an object of category ": "presence",
    "Where is the center of ": "relation", "Which object occupies the larger bounding box ": "size",
}
ARMS = ("base", "natural", "balanced")


def task_of(question):
    task, = [name for prefix, name in PREFIXES.items() if question.startswith(prefix)]
    return task


def prepare(project, c):
    release = project / c["coco_release"]
    photos = {str((release / r["file"]).resolve()): r
              for r in lines(pinned(release / "manifest.jsonl", c["coco_manifest_sha256"])) if r["split"] == "dev"}
    rows, labels, bindings, seen = [], {}, {}, set()
    for key, arm in c["arms"].items():
        run = project / arm["run"]
        ready = json.loads(pinned(run / "dataset/receipt.json", arm["dataset_sha256"]).read_bytes())
        dev = pinned(run / ready["outputs"]["dev"], c["dev_sha256"])
        if ready["output_sha256"]["dev"] != c["dev_sha256"]:
            raise ValueError("The source training receipt has a different development version")
        submission = json.loads(pinned(run / "train/submission.json", arm["submission_sha256"]).read_bytes())
        if submission["step"] != arm["training_step"]:
            raise ValueError("Training identity differs")
        checkpoint = project / arm["checkpoint"]
        for name, expected in arm["files"].items():
            pinned(checkpoint / name, expected)
        if json.loads((checkpoint / "trainer_state.json").read_bytes())["global_step"] != c["update"]:
            raise ValueError("The saved checkpoint is a different training update")
        bindings[key] = dict(base_model=str(project / c["model"]), checkpoint=str(checkpoint),
                             data_receipt_sha256=arm["dataset_sha256"],
                             checkpoint_sha256={k: v for k, v in arm["files"].items() if k.startswith("adapter_")})
        if not rows:
            for ordinal, item in enumerate(lines(dev)):
                [user, assistant], [image] = item["messages"], item["images"]
                media = str(Path(image).resolve(strict=True))
                if (user["role"], assistant["role"]) != ("user", "assistant") or not user["content"].startswith("<image>\n"):
                    raise ValueError("Frozen development prompt/answer roster differs")
                question = user["content"].removeprefix("<image>\n")
                if (media, question) in seen or not assistant["content"].strip():
                    raise ValueError("Missing label or repeated development prompt")
                seen.add((media, question))
                photo = photos[media]
                rows.append(dict(question_id=ordinal, image=media, image_id=photo["official_image_id"],
                                 image_sha256=photo["sha256"], question=question))
                labels[str(ordinal)] = {"answer": assistant["content"], "task": task_of(question)}
    if (len(rows) != c["rows"] or len({r["image_id"] for r in rows}) != c["groups"]
            or Counter(r["task"] for r in labels.values()) != c["per_task"]):
        raise ValueError("Frozen development denominators differ")
    return rows, labels, bindings


def worker(project, c, runtime):
    rank = int(os.environ["SLURM_PROCID"])
    if (not 0 <= rank < c["cards"] or os.environ["SLURM_JOB_ID"] != c["parent"]
            or int(os.environ["SLURM_NTASKS"]) != c["cards"]):
        raise ValueError("Unexpected evaluation rank geometry")
    root = project / c["output"]
    intent = json.loads((root / "intent.json").read_bytes())
    prompts = json.loads(pinned(root / "dev-prompts.json", intent["prompts_sha256"]).read_bytes())
    if len(prompts) != c["rows"]:
        raise ValueError("Frozen prompt count differs")
    target = root / f"rank-{rank:02d}"
    active = target / "runtime-cache"
    for key in ("HOME", "HF_HOME", "MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR", "XDG_CACHE_HOME"):
        path = active / key.lower()
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    for arm, modes in (("natural", ("base", "adapter")), ("balanced", ("adapter",))):
        binding = pinned(root / f"eval-binding-{arm}.json", intent["binding_sha256"][arm])
        runtime.generate(project / c["arms"][arm]["run"], binding, project / c["model"], target / arm, POLICY,
                         read_holdout=lambda _: ({"output_sha256": {"test": c["dev_sha256"]}},
                                                 prompts[rank::c["cards"]]), arms=modes)


def normalized(text):
    return text.strip().casefold().rstrip(".!").strip()


def grade(project, c, rows, labels, outcome):
    from minicpm import wait_for_successful_step
    root = project / c["output"]
    data = {arm: {} for arm in ARMS}
    steps = set()
    for rank in range(c["cards"]):
        expected = [row["question_id"] for row in rows[rank::c["cards"]]]
        by_arm = {}
        for key in ("natural", "balanced"):
            target = root / f"rank-{rank:02d}" / key
            record = json.loads((target / "predictions.json").read_bytes())
            steps.add(record["slurm"])
            if (record["planned"] != len(expected) or record["heldout_sha256"] != c["dev_sha256"]
                    or record["policy"] != POLICY):
                raise ValueError("Intermediate dev predictions differ from their receipt")
            by_arm[key] = target, record
        for arm in ARMS:
            target, record = by_arm["natural" if arm=="base" else arm]
            key = "base" if arm == "base" else "adapter"
            ref = record["arms"][key]
            predictions = lines(pinned(target / ref["path"], ref["sha256"]))
            if [x["question_id"] for x in predictions] != expected:
                raise ValueError("Incomplete or reordered development predictions")
            counts = Counter(x["status"] for x in predictions)
            if (not set(counts) <= {"scored", "failed"} or record["counters"][key] !=
                    {"completed": counts["scored"], "failed": counts["failed"]}):
                raise ValueError("Per-rank prediction denominator differs")
            for row in predictions:
                ident = str(row["question_id"])
                gold = normalized(labels[ident]["answer"])
                ok = row["status"] == "scored" and normalized(row["answer"]) == gold
                data[arm][ident] = dict(correct=ok, failed=row["status"]=="failed")
    step, = steps
    wait_for_successful_step(step, c["label"])
    result = {}
    for task in (*c["per_task"], "all"):
        ids = [ident for ident in labels if task=="all" or task==labels[ident]["task"]]
        result[task] = dict(rows=len(ids), arms={arm:{
            "accuracy":sum(data[arm][ident]["correct"] for ident in ids)/len(ids),
            "failed":sum(data[arm][ident]["failed"] for ident in ids)} for arm in ARMS})
    write(root / "per-question.json", data)
    write(root / "result.json", dict(slurm=step, source_updates=c["update"], dev_sha256=c["dev_sha256"],
                                    per_question_sha256=digest(root / "per-question.json"), scores=result,
                                    first_phase="development only", terminal_returncode=outcome.returncode))


def submit(project, home, c, runtime):
    from dispatch_domain_training_batch import admit, command
    from minicpm import validate
    for name, expected in c["source_files"].items():
        pinned(home / name, expected)
    prior = command("sacct", "-nP", "-S", "2026-12-03T00:00:00", "-j", c["parent"], "-o", "JobIDRaw,JobName%100")
    if any(line.split("|")[-1].strip() == c["label"] for line in prior.splitlines()):
        raise ValueError("This development comparison already ran")
    rows, labels, bindings = prepare(project, c)
    for name, expected in c["runtime_pins"].items():
        pinned(project / c["runtime_source"] / "tools" / name, expected)
    admit(home, dict(c, cards=len(c["nodes"])*8))
    output = project / c["output"]
    output.mkdir(mode=0o700)
    write(output / "dev-prompts.json", rows)
    write(output / "dev-labels.private.json", labels)
    fingerprints = {}
    for arm, value in bindings.items():
        path = output / f"eval-binding-{arm}.json"
        write(path, value)
        fingerprints[arm] = digest(path)
    write(output / "intent.json", dict(prompts_sha256=digest(output / "dev-prompts.json"),
                                       binding_sha256=fingerprints, rows=len(rows), source_updates=c["update"]))
    assets = validate(json.loads(pinned(project / c["recipe"], c["recipe_sha256"]).read_bytes()))["assets"]
    count = c["cards"]
    slurm = ["srun", f"--jobid={c['parent']}", f"--nodes={count}", f"--ntasks={count}",
             "--ntasks-per-node=1", "--gres=dcu:1", "--exact", "--exclusive", "--mem=64000M", "--immediate=30",
             f"--time={c['minutes']}", f"--nodelist={','.join(c['nodes'])}", f"--job-name={c['label']}"]
    args = ["python3", "-B", str(Path(__file__)), "worker", str(project), str(home)]
    outcome = subprocess.run([*slurm, *runtime.evaluation_container(project, output, assets, args)], check=True)
    grade(project, c, rows, labels, outcome)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("submit", "worker"))
    parser.add_argument("project", type=Path)
    parser.add_argument("home", type=Path)
    args = parser.parse_args()
    c = json.loads((args.home / "claim.json").read_bytes())
    source = args.project / c["runtime_source"] / "tools"
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(source / "gen_long_training"), str(source)]
    import minicpm_eval as runtime
    if args.action == "worker":
        worker(args.project, c, runtime)
    else:
        submit(args.project, args.home, c, runtime)


if __name__ == "__main__":
    main()
