"""Run a VizWiz endpoint comparison when both original training steps finish."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cluster_node_heartbeat import write_snapshot
from cluster_workbench_training import register
from collect_cluster_workbench_slurm import fields, read as query
from publish_training_queue import export, publish
from textvqa_effect import official_evaluator
from vlm_long_training import gqa_predict, vizwiz


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def queue_event(project, c, home, state, reason, step=None, native=None):
    import fcntl
    path = project / "control/training-submission-queue/latest.json"
    stamp = datetime.now(timezone.utc).isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / ".evaluation-publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = read(path)
        id_ = c["queue_id"]
        preserved = [entry for entry in old["entries"] if entry["id"] != id_]
        line = dict(id=id_, title=c["title"], state=state, requested_cards=8, priority=4, reason=reason)
        snapshot = export(dict(instance_id=old["instance_id"], entries=[line]),
                          dict(observed_at=stamp, entries={id_: {"step": step, "state": native}}))
        snapshot["entries"] = snapshot["entries"] + preserved
        publish(path, snapshot)
    write_snapshot(home / "queue-event.json", dict(observed_at=stamp, state=state, reason=reason, slurm=step,
                                                   native_state=native, queue_id=c["queue_id"]))


def training_adapters(project, c):
    adapters = {}
    for arm, cfg in c["arms"].items():
        root = project / cfg["run"]
        sub = root / "submission.json"
        if sha(sub) != cfg["submission_sha256"] or read(sub)["step"] != cfg["step"]:
            raise ValueError("Original Gemma submission identity differs")
        native = [line.split("|")[:4] for line in query("sacct", "-nP", "-j", cfg["step"],
                   "-o", "JobIDRaw,State,ExitCode,Elapsed") if line.startswith(cfg["step"] + "|")]
        if not native or native[0][1] in {"PENDING", "RUNNING", "COMPLETING"}:
            continue
        if len(native) != 1 or native[0][1:3] != ["COMPLETED", "0:0"]:
            raise ValueError(f"Original Gemma step failed: {cfg['step']} {native[0][1]}")
        final = root / "train-result.json"
        checkpoint = root / "model-output" / f"checkpoint-{c['steps']}"
        if not final.is_file() or not (checkpoint / "trainer_state.json").is_file():
            continue
        result = read(final)
        if (result["slurm"] != cfg["step"] or int(result["step"]) != c["steps"]
                or result["phase"] != "target_completed" or Path(result["checkpoint"]).resolve(strict=True) != checkpoint
                or read(checkpoint / "trainer_state.json")["global_step"] != c["steps"]
                or sha(root / "data/data.json") != cfg.get("data_manifest_sha256", c["data_manifest_sha256"])):
            raise ValueError("Final checkpoint differs from the frozen matched training")
        required = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json", "optimizer.pt", "scheduler.pt",
                    *(f"rng_state_{j}.pth" for j in range(64)))
        if not all((checkpoint / name).is_file() and (checkpoint / name).stat().st_size > 0 for name in required):
            raise ValueError(f"Final checkpoint misses a required file: {cfg['step']}")
        adapters[arm] = dict(path=checkpoint.relative_to(project).as_posix(),
                            members={n: sha(checkpoint / n) for n in gqa_predict.CHECKPOINT_FILES},
                            result_sha256=sha(final), slurm=cfg["step"], native=native[0])
        if "final_training_results" in c and (
            adapters[arm]["result_sha256"] != c["final_training_results"][arm]
            or adapters[arm]["members"] != c["final_adapter_files"][arm]
        ):
            raise ValueError("Recovered evaluation differs from the already verified final weights")
    return adapters


def choose_node(c):
    taken = set()
    from dispatch_domain_training_batch import admit
    approved = Path(__file__).resolve().parents[2]
    for node in c["node_candidates"]:
        try:
            admit(approved, dict(parent=c["parent"], nodes=[node], cards=8))
            return node
        except ValueError as error:
            taken.add(str(error))
    raise ValueError("No approved eight-card node is available: " + "; ".join(sorted(taken)))


def native_record(parent, label):
    matches = [r for v in query("scontrol", "show", "step", "-o", parent) if (r := fields(v)).get("Name") == label]
    if len(matches) > 1:
        raise ValueError("More than one Slurm step matches the VizWiz scope")
    return matches[0] if matches else None


def run(project, claim, runtime_path, home):
    c = read(claim)
    if sha(runtime_path) != c["runtime_sha256"]:
        raise ValueError("Previously qualified Gemma runtime differs")
    runtime = gqa_predict.evaluation_runtime(project, runtime_path)
    prompts = project / c["prompts"]
    plan = project / c["plan"]
    if sha(prompts) != c["prompts_sha256"] or sha(plan) != c["plan_sha256"]:
        raise ValueError("Frozen VizWiz plan differs")
    prompt_doc = gqa_predict.read_prompts(project, c["prompts"], c["prompts_sha256"], "gemma")
    if len(prompt_doc["prompts"]) != 256:
        raise ValueError("The paired endpoint plan must have 256 images")
    out = project / c["output"]
    label = "vlm-gemma-" + out.name
    if out.exists() or native_record(c["parent"], label) is not None:
        raise ValueError("Original endpoint evaluation has an existing receipt")
    queue_event(project, c, home, "planned", "等待两个原作业完成 384 步，随后自动核对检查点和空闲节点")
    try:
        end = monotonic() + c["wait_minutes"] * 60
        while True:
            adapters = training_adapters(project, c)
            if adapters.keys() == c["arms"].keys():
                break
            if monotonic() >= end:
                raise TimeoutError("The original two checkpoints did not finish within the observation window")
            sleep(20)
        adapter_path = home / "adapters.json"
        gqa_predict.emit(adapter_path, dict(schema=1, base_checkpoint_sha256=gqa_predict.base_identity(runtime),
                          adapters={arm: {key: row[key] for key in ("path", "members")}
                                    for arm, row in adapters.items()}))
        write_snapshot(home / "admission.json", dict(adapters=adapters, plan_sha256=c["plan_sha256"]))
        node = choose_node(c)
        argv = [sys.executable, "-B", str(Path(vizwiz.__file__).resolve()), "--project", str(project),
                "predict", "--runtime", runtime_path.relative_to(project).as_posix(),
                "--adapters", adapter_path.relative_to(project).as_posix(), "--prompts", c["prompts"],
                "--prompts-sha256", c["prompts_sha256"], "--run", c["output"], "--parent", c["parent"],
                "--nodes", node, "--minutes", str(c["minutes"]), "--execute"]
        with (home / "predict.log").open("xb") as log:
            proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            for _ in range(160):
                try:
                    native = native_record(c["parent"], label)
                except (subprocess.SubprocessError, ValueError):
                    native = None
                if native:
                    if "gres/dcu=8" not in native["TRES"]:
                        raise ValueError("Unexpected VizWiz evaluation device count")
                    register(project, c["output"], native["StepId"], native["Name"], native["StartTime"],
                             kind="evaluation", title=c["title"])
                    queue_event(project, c, home, "planned", "已取得原生 Slurm 回执", native["StepId"], native["State"])
                    break
                if proc.poll() is not None:
                    break
                sleep(2)
            if proc.wait() != 0:
                raise ValueError("Original VizWiz evaluator exited; inspect predict.log and native receipt")
        terminal = read(out / "terminal.json")
        framework = Path(runtime["pythonpath"][-1])
        result = vizwiz.score_scope(project, plan.read_bytes(), (out / "predictions.json").read_bytes(),
                                    official_evaluator(framework))
        gqa_predict.emit(out / "score.json", result)
        queue_event(project, c, home, "planned", "三组原生盲测和评分已写入共享盘", terminal["step"], "COMPLETED")
    except Exception as error:
        row = native_record(c["parent"], label)
        if row is not None and row["State"] in {"RUNNING", "PENDING", "COMPLETING"}:
            queue_event(project, c, home, "planned", str(error), row["StepId"], row["State"])
        else:
            queue_event(project, c, home, "blocked", str(error))
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "claim", "runtime", "state_dir"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.project.resolve(strict=True), args.claim, args.runtime, args.state_dir)


if __name__ == "__main__":
    main()
