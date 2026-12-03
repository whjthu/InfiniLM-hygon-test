"""Run and score independent one-device arms through the existing Slurm allocation."""

from argparse import ArgumentParser
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

from dispatch_domain_training_batch import admit, command, digest, write_once


def launch(project, home, claim, claim_sha):
    if digest(claim) != claim_sha:
        raise ValueError("Frozen comparison changed")
    plan = json.loads(claim.read_bytes())
    runtime_path = project / plan["runtime"]
    worker = Path(__file__).with_name("vision_scratch_comparison.py")
    if digest(runtime_path) != plan["runtime_sha256"] or digest(worker) != plan["source_sha256"]:
        raise ValueError("Reviewed application runtime changed")
    rt = json.loads(runtime_path.read_bytes())
    root = project / plan["output"]
    nodes = list(plan["candidate_nodes"].values())
    attempt = plan.get("attempt", 1)
    if type(attempt) is not int or not 1 <= attempt <= 10:
        raise ValueError("Invalid experiment attempt")
    names = {key: f"scratch-eurosat-{key}-v{attempt}" for key in plan["arms"]}
    if len(nodes) != len(set(nodes)) or set(plan["candidate_nodes"]) != set(names):
        raise ValueError("Each controlled arm needs its own eligible node")
    with (home / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        history = command("sacct", "-nP", "-S", "2026-12-03T00:00:00", "-j", plan["parent"],
                          "-o", "JobIDRaw,State,JobName%100").splitlines()
        matches = [line for line in history if line.split("|")[-1] in names.values()]
        if matches or (home / "intent.json").exists() or root.exists():
            return {"state": "RECONCILE_ORIGINAL", "native": matches}
        admit(home, {"parent": plan["parent"], "nodes": nodes, "cards": len(nodes) * 8})
        write_once(home / "intent.json", {"claim_sha256": claim_sha, "nodes": plan["candidate_nodes"], "labels": names,
                                         "requested_devices_per_node": 1})
        root.mkdir(mode=0o700)
        mounts = [f"{project}:{project}:ro", f"{root}:{root}:rw", "/opt/hyhal:/opt/hyhal:ro"]
        mounts.extend(f"{source}:{target}:ro" for source, target in rt["bind_ro"].items())
        containers = [rt["apptainer"], "exec", "--rocm", "--no-home", "--bind", ",".join(mounts),
                      rt["container"], "/bin/bash", "-c", 'set -e; source /opt/dtk/env.sh; exec "$@"', "scratch-model"]
        shared = ["env", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "PYTHONNOUSERSITE=1", "OMP_NUM_THREADS=1",
                  "PYTHONPATH=" + ":".join(rt["pythonpath"])]
        base = [str(worker), str(project), str(claim), claim_sha]
        processes = {}
        with ExitStack() as stack:
            for key, label in names.items():
                cache = root / (key + "-runtime")
                for part in (".config", "miopen-db", "miopen-cache"):
                    (cache / part).mkdir(parents=True)
                env = [*shared, f"HOME={cache}", f"XDG_CONFIG_HOME={cache}/.config",
                       f"MIOPEN_USER_DB_PATH={cache}/miopen-db", f"MIOPEN_CUSTOM_CACHE_DIR={cache}/miopen-cache"]
                flags = ["srun", f"--jobid={plan['parent']}", "--nodes=1", "--ntasks=1", "--gres=dcu:1", "--exact",
                         "--immediate=40", "--mem=64000M", f"--time={plan['wall_minutes']}",
                         f"--nodelist={plan['candidate_nodes'][key]}", f"--job-name={label}"]
                argv = [*flags, *containers, *env, "python3", "-B", base[0], "train", *base[1:], str(root / key), "--arm", key]
                file = stack.enter_context((home / (key + ".log")).open("xb"))
                processes[key] = subprocess.Popen(argv, cwd=project, stdin=subprocess.DEVNULL,
                                                  stdout=file, stderr=subprocess.STDOUT)
            exits = {key: proc.wait() for key, proc in processes.items()}
        write_once(home / "process-exits.json", exits)
        if any(exits.values()):
            return {"state": "NATIVE_FAILURE", "exits": exits}
        for _ in range(12):
            steps = [json.loads((root / key / "train-result.json").read_bytes())["step"] for key in names]
            lines = command("sacct", "-nP", "-j", ",".join(steps), "-o", "JobIDRaw,State,ExitCode").splitlines()
            if all(f"{step}|COMPLETED|0:0" in lines for step in steps):
                break
            sleep(5)
        with (home / "independent-score.log").open("xb") as log:
            subprocess.run([sys.executable, "-B", base[0], "score", *base[1:], str(root)], check=True,
                           cwd=project, stdout=log, stderr=subprocess.STDOUT, timeout=120)
        return {"state": "SCORED", "steps": dict(zip(names, steps, strict=True)),
                "score_sha256": digest(root / "independent-score.json")}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("home", type=Path)
    p.add_argument("claim", type=Path)
    p.add_argument("claim_sha256")
    args = p.parse_args()
    print(json.dumps(launch(args.project.resolve(strict=True), args.home.resolve(strict=True), args.claim,
                            args.claim_sha256), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
