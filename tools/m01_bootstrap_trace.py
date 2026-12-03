"""Run the existing Qwen TextVQA worker with per-node bootstrap evidence."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
from time import monotonic, sleep


def require(condition, message):
    if not condition:
        raise ValueError(message)


def record(run, phase, **values):
    node = socket.gethostname().split(".", 1)[0]
    payload = {"phase": phase, "node": node, "utc": datetime.now(timezone.utc).isoformat(), **values}
    with (run / "node-logs" / f"{node}.bootstrap.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\n")


def load(source):
    sys.path.insert(0, str(source))
    import m01_training

    require(Path(m01_training.__file__).resolve() == source / "m01_training.py", "Unexpected Qwen worker source")
    return m01_training


def media_binding(project, data):
    canonical = (data / "data/images").resolve(strict=True)
    require(canonical.is_relative_to(project), "The TextVQA media directory is outside the project")
    observed = set()
    counts = {}
    for split in ("train", "dev"):
        counts[split] = 0
        with (data / f"data/{split}.jsonl").open(encoding="utf-8") as lines:
            for line in lines:
                name, = json.loads(line)["images"]
                path = Path(name)
                require(path.is_absolute() and path.is_relative_to(project) and ".." not in path.parts
                        and re.fullmatch(r"[0-9a-f]{16}\.jpg", path.name), "Unexpected image path in frozen TextVQA JSONL")
                observed.add(path.parent)
                counts[split] += 1
    require(observed and all(path.resolve(strict=True) == canonical for path in observed),
            "The dataset refers to images outside its original media directory")
    return counts, [f"{canonical}:{target}:ro" for target in sorted(observed)]


def training_input(args, module):
    ready = module.check_data(args.data)
    manifest_sha = module.file_hash(args.data / "data/data.json")
    if args.dataset_contract is None:
        require(ready["rows"] == {"train": 32308, "dev": 4649}, "Expected the full frozen Qwen TextVQA input")
        display = {"title": "Qwen3-VL 全量文字问答试训", "method": "TextVQA LoRA SFT 和按节点启动跟踪",
                   "name": "TextVQA", "version": "0.5.1"}
    else:
        require(args.dataset_contract.is_relative_to(args.project), "Dataset contract must be below the shared project")
        contract = json.loads(args.dataset_contract.read_bytes())
        require(set(contract) == {"data_manifest_sha256", "data_manifest_contract", "display"},
                "Unexpected dataset contract fields")
        display = contract["display"]
        require(set(display) == {"title", "method", "name", "version"} and
                all(isinstance(value, str) and value.strip() for value in display.values()),
                "A dataset contract needs nonempty workbench labels")
        require(contract["data_manifest_sha256"] == manifest_sha and
                isinstance(contract["data_manifest_contract"], str) and
                ready.get("contract") == contract["data_manifest_contract"],
                "Prepared data bytes or schema differ from the dataset contract")
    counts, binds = media_binding(args.project, args.data)
    require(counts == ready["rows"], "Actual input row count differs from data receipt")
    return ready, manifest_sha, binds, display


def check_visible_media(data):
    rank = int(os.environ.get("SLURM_NODEID", "0"))
    step = os.environ.get("SLURM_JOB_ID", "") + "." + os.environ.get("SLURM_STEP_ID", "")
    require(re.fullmatch(r"[0-9]+\.[0-9]+", step), "Visibility check must run in a numbered Slurm step")
    paths, counts = set(), {}
    for split in ("train", "dev"):
        counts[split] = 0
        with (data / f"data/{split}.jsonl").open(encoding="utf-8") as lines:
            for line in lines:
                name, = json.loads(line)["images"]
                paths.add(Path(name))
                counts[split] += 1
    ordered = sorted(paths, key=lambda path: sha256(path.name.encode()).digest())
    checked = ordered if rank == 0 else ordered[:64]
    for path in checked:
        require(path.is_file() and path.stat().st_size > 3, f"Missing or empty mounted TextVQA media: {path.name}")
    for path in ordered[:64]:
        with path.open("rb") as stream:
            require(stream.read(3) == b"\xff\xd8\xff", f"Mounted TextVQA JPEG magic differs: {path.name}")
    print(json.dumps({"step": step, "rank": rank, "node": socket.gethostname().split(".", 1)[0], "rows": counts,
                      "unique_paths": len(paths), "paths_verified": len(checked), "jpeg_samples": 64}), flush=True)


def completed_row(scheduler, step, *, clock=monotonic, wait=sleep):
    deadline = clock() + 40
    while True:
        rows = scheduler("sacct", "-nP", "-j", step, "--duplicates", "-o", "JobIDRaw,State,ExitCode")
        found = [row.strip().split("|")[:3] for row in rows if row.startswith(step + "|")]
        require(len(found) <= 1 and all(len(row) == 3 for row in found), "Ambiguous original accounting row")
        if found and found[0][1] not in {"PENDING", "RUNNING", "COMPLETING", "CONFIGURING"}:
            return found[0] == [step, "COMPLETED", "0:0"]
        remaining = deadline - clock()
        require(remaining > 0, "Original job accounting did not settle within the observation window")
        wait(min(2, remaining))


def worker(project, data, run, source, nodes, steps, port, learning_rate=None):
    module = load(source)
    rank = int(os.environ["SLURM_NODEID"])
    handle = os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"]
    require(0 <= rank < nodes and re.fullmatch(r"[0-9]+\.[0-9]+", handle), "Invalid Slurm worker identity")
    roster = module.scheduler("scontrol", "show", "hostnames", os.environ["SLURM_STEP_NODELIST"])
    require(len(roster) == nodes, "Slurm worker node count differs")
    count = len(os.sched_getaffinity(0))
    record(run, "host_enter", handle=handle, node_rank=rank, allowed_cpus=count)
    targets = socket.getaddrinfo(roster[0], port, type=socket.SOCK_STREAM)
    require(targets, "Bootstrap host lookup returned no network address")
    record(run, "master_resolved", node_rank=rank, master=roster[0], address_count=len(targets))
    old_exec = os.execv

    def trace_exec(executable, argv):
        require(argv[-3:-1] == ["/bin/bash", "-c"] and argv[-1].startswith("set -e; source /opt/dtk/env.sh; exec "),
                "Unexpected Qwen container invocation; update the observer before running")
        log = shlex.quote(str(run / "node-logs" / f"rank-{rank}.container.log"))
        pref = f"printf '%s %s\\n' \"$(date -u +%FT%TZ)\" container_enter >> {log}; "
        stage = f"printf '%s %s\\n' \"$(date -u +%FT%TZ)\" dtk_ready >> {log}; "
        body = argv[-1].replace("source /opt/dtk/env.sh; ", "source /opt/dtk/env.sh; " + stage, 1)
        for key, value in {"PYTHONUNBUFFERED": "1", "NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,NET"}.items():
            os.environ["APPTAINERENV_" + key] = value
        mounts = json.loads((run / "data-mounts.json").read_bytes())["media_mounts"]
        require(mounts and all("," not in x for x in mounts), "Invalid prepared TextVQA mounts")
        command = argv[:-1]
        bind = command.index("--bind") + 1
        command[bind] = ",".join([command[bind], *mounts])
        record(run, "container_exec", node_rank=rank, media_mounts=mounts)
        old_exec(executable, [*command, pref + body])

    os.execv = trace_exec
    opts = {} if learning_rate is None else {"learning_rate": learning_rate}
    module.worker(run, project, nodes, roster[0], steps, port, "", data, **opts)


def submit(args):
    module = load(args.source)
    from cluster_node_heartbeat import write_snapshot
    from collect_cluster_workbench_slurm import fields

    require(args.run.parent.is_relative_to(args.project) and args.source.is_relative_to(args.project)
            and args.data.is_relative_to(args.project), "Use the active shared project for code, data, and output")
    require(len(args.nodes) in (1, 8, 16) and len(set(args.nodes)) == len(args.nodes)
            and all(re.fullmatch(r"f[0-9]+r[0-9]+n[0-9]+", node) for node in args.nodes), "Invalid Slurm roster")
    repo = Path(__file__).resolve().parents[1]
    holds = repo / "coordination/training"
    for file, active in (("user-slurm-node-holds.json", "HELD_BY_USER"),
                         ("infiniops-slurm-node-hold.json", "HELD_FOR_INFINIOPS")):
        hold = json.loads((holds / file).read_bytes())
        require(hold["state"] in {active, "RELEASED_BY_USER"}, "Invalid reserved node manifest")
        require(hold["state"] != active or not set(hold["nodes"]).intersection(args.nodes), "User reservation intersects the run")
    extended = len(args.nodes) == 16 and args.dataset_contract is not None
    pilot = args.validation_updates
    maximum = 16 if len(args.nodes) == 1 and pilot is None else (1920 if extended else 960)
    max_minutes = 1440 if extended else 720
    require(re.fullmatch(r"[0-9]+", args.parent) and re.fullmatch(r"[A-Za-z0-9-]{1,50}", args.run.name)
            and 0 < args.steps <= maximum and 1 <= args.minutes <= max_minutes
            and 1024 <= args.port <= 65535, "Invalid run budget")
    require(args.learning_rate is None or math.isfinite(args.learning_rate) and args.learning_rate > 0,
            "Learning rate must be positive and finite")
    require(pilot is None or (len(args.nodes) == 1 and args.learning_rate is not None and 0 < pilot <= 5 < args.steps),
            "Schedule validation needs one node, a fixed rate, and at most five actual updates")
    ready, manifest_sha, binds, display = training_input(args, module)
    module.check_allocation(args.parent, args.nodes)
    if args.preflight_only:
        require(not args.run.exists(), "Run namespace is in use")
        for path in (*module.runtime_paths(args.project), Path(module.APPTAINER), args.source / "m01_training_log.py"):
            require(path.exists(), f"Required installed Qwen runtime path missing: {path.name}")
        print(json.dumps({"data_manifest_sha256": manifest_sha, "rows": ready["rows"], "parent": args.parent,
                          "nodes": args.nodes, "media_mounts": binds, "learning_rate": args.learning_rate}, ensure_ascii=False))
        return
    for line in module.scheduler("scontrol", "show", "step", "-o", args.parent):
        row = fields(line)
        if row.get("State") in {"RUNNING", "COMPLETING", "PENDING"} and "gres/dcu=" in row.get("TRES", ""):
            active = set(module.scheduler("scontrol", "show", "hostnames", row["NodeList"]))
            require(not active.intersection(args.nodes), "An active GPU owner occupies the diagnostic roster")
    module.shared(args.run.parent)
    args.run.mkdir(mode=0o700)
    write_snapshot(args.run / "data-mounts.json", {"rows": ready["rows"], "media_mounts": binds})
    if pilot is not None:
        write_snapshot(args.run / "validation-schedule.json",
                       {"updates": pilot, "optimizer_horizon": args.steps, "learning_rate": args.learning_rate})
    logs = args.run / "node-logs"
    logs.mkdir()
    label = "m01-trace-" + args.run.name
    source = Path(__file__).resolve()
    command = ["srun", f"--jobid={args.parent}", f"--job-name={label}", f"--nodes={len(args.nodes)}",
               f"--ntasks={len(args.nodes)}", "--ntasks-per-node=1", "--gres=dcu:8", "--mem=224000M",
               "--exclusive", "--kill-on-bad-exit=1", "--immediate=60", f"--time={args.minutes}",
               f"--nodelist={','.join(args.nodes)}", f"--output={logs}/%N.stdout", f"--error={logs}/%N.stderr",
               sys.executable, "-u", "-B", str(source), "worker", str(args.project), str(args.data), str(args.run),
               str(args.source), str(len(args.nodes)), str(args.steps), str(args.port)]
    if args.learning_rate is not None:
        command.append(str(args.learning_rate))
    write_snapshot(args.run / "launch-intent.json", {"command": command, "label": label, "source": str(args.source),
                   "data_manifest_sha256": manifest_sha, "scope": "fresh_optimizer", "learning_rate": args.learning_rate})
    write_snapshot(args.run / "workbench.json", {"schema": 1, "title": display["title"],
        "model": "Qwen3-VL-8B-Instruct", "method": display["method"], "target_steps": pilot or args.steps,
        "dataset": {"name": display["name"], "version": display["version"], **ready["rows"],
                    "manifest": str(args.data / "data/data.json")},
        "metrics": {"path": "loss.jsonl", "format": "jsonl"}, "script": source.relative_to(args.project).as_posix(),
        "repo_script": "tools/m01_bootstrap_trace.py"})
    subprocess.run(command, check=True)
    final = dict(module.checkpoints(args.run, len(args.nodes) * 8))
    expected = pilot or args.steps
    require(expected in final, "No complete numbered Qwen checkpoint found")
    saved = json.loads((args.run / "submission.json").read_bytes())
    require(completed_row(module.scheduler, saved["step"]), "Original numbered job did not complete cleanly")
    module.finalize(args.run, expected, final[expected])


def main():
    if sys.argv[1:2] == ["check-visible-media"]:
        return check_visible_media(Path(sys.argv[2]))
    if sys.argv[1:2] == ["worker"]:
        project, data, run, source, nodes, steps, port, *override = sys.argv[2:]
        require(len(override) <= 1, "Expected at most one learning-rate override")
        rate = float(override[0]) if override else None
        return worker(Path(project), Path(data), Path(run), Path(source), int(nodes), int(steps), int(port), rate)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "data", "run", "source"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--nodes", nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--minutes", type=int, default=30)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--validation-updates", type=int)
    parser.add_argument("--dataset-contract", type=lambda value: Path(value).resolve())
    parser.add_argument("--preflight-only", action="store_true")
    submit(parser.parse_args())


if __name__ == "__main__":
    main()
