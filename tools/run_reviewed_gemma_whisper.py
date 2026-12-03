"""Submit two reviewed, nonoverlapping Slurm training plans with immutable receipts."""

from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
from time import monotonic, sleep

from dispatch_domain_training_batch import admit, command, digest
from publish_training_queue import publish
from slurm_training_refill import board_projection


def read(path):
    return json.loads(path.read_bytes())


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed frozen file: {path.name}")
    return path


def native(case):
    rows = command("sacct", "-nP", "-S", case["accounting_start"], "-j", case["parent"],
                   "-o", "JobIDRaw,State,ExitCode,JobName%110").splitlines()
    names = case.get("labels") or [case["label"]]
    return [dict(zip(("step", "state", "exit_code", "label"), row.split("|"), strict=True))
            for row in rows if row.split("|")[-1].strip() in names]


def check_qualified(case):
    rows = command("sacct", "-nP", "-j", case["pilot_step"] + "," + case["reader_step"],
                   "-o", "JobIDRaw,State,ExitCode").splitlines()
    if any(f"{case[key]}|COMPLETED|0:0" not in rows for key in ("pilot_step", "reader_step")):
        raise ValueError("Original device qualification or independent reader is not complete")


def configure(project, home, key, c):
    from hashlib import sha256

    review = json.dumps(c["review_event"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    if sha256(review).hexdigest() != c["approval_sha256"]:
        raise ValueError("Exact review event changed")
    check_qualified(c)
    rt = checked(project / c["runtime"], c["runtime_sha256"])
    checked(project / c["pilot_proof"], c["pilot_sha256"])
    run = project / c["output"]
    if run.exists():
        raise ValueError("The planned output namespace already exists")
    if key == "gemma":
        data = project / c["release"]
        blind = project / c["blind_release"]
        checked(data / "receipt.json", c["release_sha256"])
        checked(blind / "receipt.json", c["blind_sha256"])
        checked(blind / "blind-inputs.jsonl", c["blind_inputs_sha256"])
        if read(blind / "receipt.json").get("evaluation_only") is not True:
            raise ValueError("Evaluation release is not marked evaluation only")
        registry = project / c["source"] / "tools/vlm_long_training"
        for name, pin in c["source_pins"].items():
            checked(registry / name, pin)
        ds = data / "data"
        checked(ds / "data.json", c["inputs_sha256"])
        spec = read(ds / "data.json")
        pins = {"data.json": c["inputs_sha256"], "media.json": spec["media_sha256"],
                **{f"{name}.jsonl": pin for name, pin in spec["jsonl_sha256"].items()}}
        if spec["rows"]["train"] != 24000 or spec["rows"]["dev"] != 1024:
            raise ValueError("Unexpected Gemma training or development row count")
        for name, pin in pins.items():
            checked(ds / name, pin)
        argv = [sys.executable, "-B", str(registry / "launch.py"), "train", "gemma", str(run),
                str(project), str(rt), c["parent"], ",".join(c["nodes"]), str(c["steps"]), str(c["minutes"]),
                str(c["port"]), c["lr"], str(c["checkpoint_interval"])]
        return run, pins, argv, ds
    prior = checked(project / c["prior_plan"], c["prior_plan_sha256"])
    checked(project / c["dose"], c["inputs_sha256"])
    checked(project / c["verify_log"], c["verify_log_sha256"])
    if read(prior)["schedule"]["updates"] != 1250:
        raise ValueError("Unexpected full Whisper scheduler horizon")
    argv = [sys.executable, "-B", __file__, "whisper", str(project), str(home),
            str(home / "claim.json"), digest(home / "claim.json")]
    return run, {}, argv, None


def whisper(project, home, case):
    plan = checked(project / case["prior_plan"], case["prior_plan_sha256"])
    cfg = read(plan)
    rt = read(checked(project / case["runtime"], case["runtime_sha256"]))
    model = cfg["model_root"]
    root = project / case["output"]
    for index, arm in enumerate(("release6k", "release20k")):
        start = monotonic()
        while True:
            if any(row["label"] == case["labels"][index] for row in native(case)):
                raise ValueError("Existing original arm detected")
            try:
                admit(home, case)
                break
            except ValueError:
                if index == 0 or monotonic() - start >= 120:
                    raise
                sleep(5)
        cache = home / ("runtime-" + arm)
        for folder in (".config", "miopen-db", "miopen-cache"):
            (cache / folder).mkdir(parents=True, exist_ok=True)
        bind = [f"{project}:{project}:ro", f"{root}:{root}:rw", f"{cache}:{cache}:rw",
                f"{model}:{model}:ro", "/opt/hyhal:/opt/hyhal:ro"]
        bind += [f"{src}:{dst}:ro" for src, dst in rt["bind_ro"].items()]
        env = ["env", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "PYTHONNOUSERSITE=1", "OMP_NUM_THREADS=1",
               "PYTHONPATH=" + ":".join(rt["pythonpath"]), f"HOME={cache}", f"XDG_CONFIG_HOME={cache}/.config",
               f"MIOPEN_USER_DB_PATH={cache}/miopen-db", f"MIOPEN_CUSTOM_CACHE_DIR={cache}/miopen-cache"]
        script = plan.parent / "whisper_matched_train.py"
        worker = [*env, "python3", "-B", str(script), "pipeline", str(project), str(plan),
                  "--plan-sha256", case["prior_plan_sha256"], "--dose-receipt-sha256", case["inputs_sha256"],
                  "--arm", arm, "--stop-at", str(case["steps"])]
        argv = ["srun", "--jobid=" + case["parent"], "--job-name=" + case["labels"][index],
                "--nodes=1", "--ntasks=1", "--gres=dcu:8", "--exclusive", "--mem=224000M", "--immediate=60",
                "--kill-on-bad-exit=1", "--time=" + str(case["minutes"]), "--nodelist=" + case["nodes"][0],
                rt["apptainer"], "exec", "--rocm", "--no-home", "--bind", ",".join(bind), rt["container"],
                "/bin/bash", "-c", "set -e; source /opt/dtk/env.sh; exec " + shlex.join(worker)]
        subprocess.run(argv, check=True)
        handoff = read(root / arm / "evaluation-handoff.json")
        if handoff["arm"] != arm or handoff["global_step"] != case["steps"]:
            raise ValueError("The complete training arm did not emit its frozen evaluation handoff")
        terminal_deadline = monotonic() + 90
        expected = {"step": handoff["step"], "label": case["labels"][index], "state": "COMPLETED", "exit_code": "0:0"}
        while expected not in native(case):
            if monotonic() >= terminal_deadline:
                raise ValueError("The complete arm did not reconcile to successful Slurm accounting")
            sleep(3)
        publish(home / (arm + "-terminal.json"), {**expected, "arm": arm, "checkpoint": handoff["checkpoint"]})


def launch(project, home, spec):
    control = project / "control/training-submission-queue"
    board = control / "latest.json"
    summary = {}
    with (control / ".publisher-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for key in ("gemma", "whisper"):
            c = spec[key]
            token = home / (key + "-intent.json")
            prior = native(c)
            if prior or token.exists():
                summary[key] = {"state": "RECONCILE_ORIGINAL", "native": prior}
                continue
            try:
                run, pins, argv, source_data = configure(project, home, key, c)
                admit(home, c)
            except (ValueError, OSError, subprocess.SubprocessError) as e:
                summary[key] = {"state": "ADMISSION_FAILED", "reason": str(e)}
                continue
            now = datetime.now(timezone.utc)
            row = dict(c, production_inventory=True, priority=1)
            receipt = home / (key + "-preflight.json")
            recipe = digest(home / "claim.json")
            ready = dict(status="READY", review_passed=True, input_sha256=c["inputs_sha256"],
                         recipe_sha256=recipe, pilot_sha256=c["pilot_sha256"],
                         preflight_reference=receipt.relative_to(project).as_posix(),
                         valid_until=(now + timedelta(minutes=20)).isoformat())
            snapshot = dict(observed_at=now.isoformat(), entries={c["id"]: ready})
            plan = dict(jobs={c["id"]: row})
            publish(receipt, dict(ready, observed_at=now.isoformat(), nodes=c["nodes"], cards=c["cards"],
                                  parent=c["parent"], use=c["use"], approval_sha256=c["approval_sha256"]))
            original = read(board)
            publish(board, board_projection(original, plan, snapshot, c["approval_sha256"],
                                            datetime.fromisoformat(ready["valid_until"])))
            publish(home / (key + "-ready-queue.json"), read(board))
            if native(c):
                raise ValueError("A native job appeared during admission")
            admit(home, c)
            run.mkdir(mode=0o700)
            if source_data:
                from shutil import copyfile

                target = run / "data"
                target.mkdir(mode=0o700)
                for name, pin in pins.items():
                    copyfile(checked(source_data / name, pin), target / name)
                    checked(target / name, pin)
            with token.open("x", encoding="utf-8") as stream:
                json.dump(dict(recipe_sha256=recipe, ready_receipt_sha256=digest(receipt),
                               expected_nodes=c["nodes"], expected_cards=c["cards"], stable_id=c["id"]), stream)
            with (home / (key + "-launch.log")).open("xb") as stream:
                child = subprocess.Popen(argv, cwd=project, stdin=subprocess.DEVNULL, stdout=stream,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            snapshot["entries"][c["id"]] = {"status": "LAUNCHER_STARTED"}
            publish(board, board_projection(read(board), plan, snapshot))
            summary[key] = {"state": "LAUNCHER_STARTED", "pid": child.pid, "nodes": c["nodes"],
                            "preflight_sha256": digest(receipt), "approval_sha256": c["approval_sha256"]}
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("launch", "whisper"))
    for name in ("project", "home", "claim"):
        parser.add_argument(name, type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()
    spec = read(checked(args.claim, args.sha256))
    if args.mode == "whisper":
        return whisper(args.project, args.home, spec["whisper"])
    print(json.dumps(launch(args.project, args.home, spec), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
