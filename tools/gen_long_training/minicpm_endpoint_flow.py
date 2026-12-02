"""Evaluate the completed MiniCPM endpoint using a previously sealed bare-base arm."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from functools import partial
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from time import monotonic, sleep

import dataset
import minicpm_eval as evaluator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


POLICY = "short-answer-v1"


def read(path):
    return json.loads(path.read_bytes())


def set_queue(project, cfg, state, reason, native=None):
    import fcntl
    from cluster_node_heartbeat import write_snapshot
    from publish_training_queue import export, publish
    stamp = datetime.now(timezone.utc).isoformat()
    path = project / "control/training-submission-queue/latest.json"
    row = dict(id=cfg["id"], title=cfg["title"], priority=4, requested_cards=cfg["cards"], state=state, reason=reason)
    with (path.parent / ".evaluation-publish.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        previous = read(path)
        submitted = {row["id"]: dict(step=native["StepId"], state=native["State"])} if native else {}
        snapshot = export(dict(instance_id=previous["instance_id"], entries=[row]),
                          dict(observed_at=stamp, entries=submitted))
        snapshot["entries"].extend(v for v in previous["entries"] if v["id"] != row["id"])
        publish(path, snapshot)
    write_snapshot(project / cfg["state_directory"] / "queue-event.json",
                   dict(observed_at=stamp, state=state, reason=reason, native=native))


def part(run, rank, world):
    ready, rows = evaluator.holdout(run)
    return ready, rows[rank::world]


def worker(project, cfg, training):
    if (os.environ["SLURM_JOB_ID"] != cfg["eval_parent"]
            or int(os.environ["SLURM_NTASKS"]) != cfg["cards"]):
        raise ValueError("Wrong evaluation parent or rank count")
    rank = int(os.environ["SLURM_PROCID"])
    if not 0 <= rank < cfg["cards"]:
        raise ValueError("Wrong evaluation rank")
    out = project / cfg["output"] / f"rank-{rank:02d}"
    cache = out.with_name("cache-" + out.name)
    cache.mkdir()
    for key in ("HOME", "HF_HOME", "MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR", "XDG_CACHE_HOME"):
        location = cache / key.lower()
        location.mkdir()
        os.environ[key] = str(location)
    evaluator.generate(project / cfg["run"], training, Path(read(training)["base_model"]), out, POLICY,
                       read_holdout=partial(part, rank=rank, world=cfg["cards"]), arms=("adapter",))


def baseline(project, cfg, rows, assets):
    from minicpm import wait_for_successful_step

    home = project / cfg["baseline_predictions"]
    doc = read(dataset.pinned(home, "predictions.json", cfg["baseline_receipt_sha256"]))
    member = doc["arms"]["base"]
    if (doc["slurm"] != cfg["baseline_step"] or doc["heldout_sha256"] != cfg["heldout_sha256"]
            or doc["model"] != assets["model"] or doc["policy"] != POLICY or doc["planned"] != len(rows)
            or member["sha256"] != cfg["baseline_predictions_sha256"]):
        raise ValueError("Sealed bare-base predictions differ in model, policy or holdout")
    wait_for_successful_step(doc["slurm"])
    source = dataset.pinned(home, member["path"], member["sha256"])
    if [r["question_id"] for r in dataset.read_manifest(source)] != [r["question_id"] for r in rows]:
        raise ValueError("Bare-base prediction order differs from frozen holdout")
    return doc, source


def final_checkpoint(project, cfg):
    work = project / cfg["training"]
    dataset.pinned(work, "submission.json", cfg["original_submission_sha256"])
    intent = read(dataset.pinned(work, "launch-intent.json", cfg["original_intent_sha256"]))
    if (intent["label"] != cfg["training_label"] or intent["steps"] != cfg["steps"]
            or intent["config_sha256"] != cfg["recipe_sha256"]):
        raise ValueError("Original training launch scope differs")
    deadline = monotonic() + cfg["wait_minutes"] * 60
    result = work / "result.json"
    while monotonic() < deadline:
        source = cfg["training_step"]
        actual = [r.split("|")[:5] for r in evaluator.read(
            "sacct", "-nP", "-j", source, "-o", "JobIDRaw,State,ExitCode,Elapsed,JobName%100") if r.startswith(source+"|")]
        if len(actual) > 1:
            raise ValueError("Ambiguous original training identity")
        if actual and actual[0][1] not in {"RUNNING", "PENDING", "COMPLETING"}:
            if actual[0][1:3] != ["COMPLETED", "0:0"] or actual[0][4] != cfg["training_label"]:
                raise ValueError(f"Original training ended {actual[0][1:3]}")
            if result.is_file():
                doc = read(result)
                cp = Path(doc["checkpoint"])
                if (doc["slurm"] != source or doc["actual_optimizer_updates"] != cfg["steps"]
                        or doc["data_receipt_sha256"] != cfg["dataset_sha256"] or doc["config_sha256"] != cfg["recipe_sha256"]
                        or cp.resolve(strict=True) != work / "model" / f"checkpoint-{cfg['steps']}"
                        or read(cp / "trainer_state.json")["global_step"] != cfg["steps"]):
                    raise ValueError("Final checkpoint receipt differs from original training")
                for name in ("adapter_config.json", "adapter_model.safetensors"):
                    dataset.pinned(cp, name, doc["checkpoint_sha256"][name])
                if "final_result_sha256" in cfg and dataset.file_hash(result) != cfg["final_result_sha256"]:
                    raise ValueError("Recovered evaluation differs from the verified terminal source")
                return result
        sleep(20)
    raise TimeoutError("Original checkpoint has not reached its verified terminal within the bounded window")


def merge(project, cfg, rows, base_doc, base_path, assets, training):
    from minicpm import wait_for_successful_step

    output = project / cfg["output"]
    world = cfg["cards"]
    parts, combined, steps = {}, {}, set()
    counts = Counter()
    for rank in range(world):
        folder = output / f"rank-{rank:02d}"
        receipt = read(folder / "predictions.json")
        values = receipt["arms"]["adapter"]
        if (set(receipt["arms"]) != {"adapter"} or receipt["model"] != assets["model"]
                or receipt["heldout_sha256"] != cfg["heldout_sha256"] or receipt["policy"] != POLICY
                or receipt["adapter_sha256"] != {key: read(training)["checkpoint_sha256"][key]
                                                for key in ("adapter_config.json", "adapter_model.safetensors")}):
            raise ValueError("Rank predicted with a different checkpoint or holdout")
        items = dataset.read_manifest(dataset.pinned(folder, values["path"], values["sha256"]))
        expected = [v["question_id"] for v in rows[rank::world]]
        if [v["question_id"] for v in items] != expected or len(items) != receipt["planned"] or set(expected) & combined.keys():
            raise ValueError("A rank prediction is missing or duplicated")
        parts[str(rank)] = dataset.file_hash(folder / "predictions.json")
        steps.add(receipt["slurm"])
        combined.update({v["question_id"]: v for v in items})
        counts.update(receipt["counters"]["adapter"])
    step, = steps
    wait_for_successful_step(step, cfg["label"])
    predictions = output / "predictions"
    predictions.mkdir()
    copyfile(base_path, predictions / "base.jsonl")
    target = predictions / "adapter.jsonl"
    dataset.write_rows(target, (combined[r["question_id"]] for r in rows))
    dataset.write(predictions / "predictions.json", dict(model=assets["model"], planned=len(rows), slurm=step, policy=POLICY,
                  heldout_sha256=cfg["heldout_sha256"], arms=dict(base=base_doc["arms"]["base"],
                    adapter=dict(path="adapter.jsonl", sha256=dataset.file_hash(target))),
                  counters=dict(base=base_doc["counters"]["base"], adapter=dict(counts)),
                  base_reused_slurm=base_doc["slurm"], base_receipt_sha256=cfg["baseline_receipt_sha256"],
                  fresh_rank_receipts=parts))
    evaluator.score(project / cfg["run"], predictions, project / cfg["annotations"], Path(assets["framework"]),
                    output / "result.json", POLICY)
    return step


def run(project, claim, cfg):
    from cluster_workbench_training import register
    from dispatch_domain_training_batch import admit, slurm_steps
    from minicpm import validate

    run = project / cfg["run"]
    output = project / cfg["output"]
    parent = cfg["eval_parent"]
    if output.exists() or any(r.get("Name") == cfg["label"] for r in slurm_steps(parent)):
        raise ValueError("Original evaluation scope exists")
    recipe = dataset.pinned(project, cfg["recipe"], cfg["recipe_sha256"])
    assets = validate(read(recipe))["assets"]
    dataset.pinned(run, "dataset/receipt.json", cfg["dataset_sha256"])
    ready, rows = evaluator.holdout(run)
    if ready["output_sha256"]["test"] != cfg["heldout_sha256"] or len(rows) != cfg["questions"]:
        raise ValueError("Frozen endpoint holdout differs")
    reused, base_path = baseline(project, cfg, rows, assets)
    set_queue(project, cfg, "planned", "等待原 MiniCPM 作业完成 1280 步，然后复用已核验底座，评估最终适配器")
    try:
        training = final_checkpoint(project, cfg)
        stage = claim.parent
        nodes = []
        for node in cfg["node_candidates"]:
            try:
                admit(stage, dict(parent=parent, nodes=[node], cards=8))
                nodes.append(node)
            except ValueError:
                pass
            if len(nodes) == cfg["cards"]:
                break
        if len(nodes) != cfg["cards"]:
            raise ValueError("No full eligible evaluation placement")
        output.mkdir(mode=0o700)
        dataset.write(output / "intent.json", dict(training=cfg["training_step"], nodes=nodes, cards=cfg["cards"],
                      adapter_result_sha256=dataset.file_hash(training), baseline_step=reused["slurm"], planned=len(rows)))
        base = ["python3", "-B", str(Path(__file__).resolve()), "worker", str(project), str(claim), str(training)]
        argv = ["srun", f"--jobid={parent}", f"--job-name={cfg['label']}", "--exact", "--exclusive", "--immediate=60",
                f"--nodes={len(nodes)}", f"--ntasks={len(nodes)}", "--ntasks-per-node=1", "--gres=dcu:1", "--mem=64000M",
                "--kill-on-bad-exit=0", f"--time={cfg['eval_minutes']}", f"--nodelist={','.join(nodes)}",
                *evaluator.evaluation_container(project, output, assets, base)]
        with (output / "slurm.log").open("xb") as log:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            for _ in range(40):
                actual = [r for r in slurm_steps(parent) if r.get("Name") == cfg["label"]]
                if len(actual) == 1:
                    native = actual[0]
                    register(project, cfg["output"], native["StepId"], native["Name"], native["StartTime"],
                             kind="evaluation", title=cfg["title"])
                    set_queue(project, cfg, "planned", "已获得 Slurm 评估步骤", native)
                    break
                if proc.poll() is not None:
                    break
                sleep(2)
            if proc.wait() != 0:
                raise ValueError("The independent GPU evaluator failed; see slurm.log")
        step = merge(project, cfg, rows, reused, base_path, assets, training)
        set_queue(project, cfg, "planned", "终点评估已评分归档", dict(StepId=step, State="COMPLETED"))
    except Exception as error:
        set_queue(project, cfg, "blocked", str(error))
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("submit", "worker"))
    parser.add_argument("project", type=Path)
    parser.add_argument("claim", type=Path)
    parser.add_argument("training", type=Path, nargs="?")
    args = parser.parse_args()
    project, claim = args.project.resolve(strict=True), args.claim.resolve(strict=True)
    if args.action == "worker":
        worker(project, read(claim), args.training)
    else:
        run(project, claim, read(claim))


if __name__ == "__main__":
    main()
