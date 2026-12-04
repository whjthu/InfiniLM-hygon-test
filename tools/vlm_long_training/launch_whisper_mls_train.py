"""Assemble the authorized one-node training launch without submitting Slurm."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shlex

from audio_release_preflight import pinned, under


def compile_launch(project, staging, plan_path, plan_sha, arm, stop):
    plan = json.loads(pinned(plan_path, plan_sha).read_bytes())
    if plan["authorized_arms"].get(arm, 0) < stop or not 1 <= stop <= plan["horizon"]:
        raise ValueError("Requested optimizer dose is not authorized for this arm")
    if arm not in {"token-mean", "utterance-mean"}:
        raise ValueError("Unknown Portuguese training arm")
    config = plan["launch"]
    if config["cards"] != 8 or config["nodes"] != 1 or not 1 <= config["minutes"] <= 1440:
        raise ValueError("Expected a bounded one-node eight-DCU scope")
    for filename, expected in config["source_sha256"].items():
        if Path(filename).name != filename:
            raise ValueError("Expected single training source members")
        pinned(staging / filename, expected)
    worker = pinned(staging / "whisper_mls_portuguese_train.py", plan["entry_sha256"])
    runtime = json.loads(pinned(under(project, config["runtime"]), config["runtime_sha256"]).read_bytes())
    binding = pinned(under(project, plan["model_assets"]), plan["model_assets_sha256"])
    required = json.loads(binding.read_bytes())
    # This must match what Whisper itself reads inside Apptainer, including symlinked model roots.
    alias = Path(required["model_root"])
    actual = alias.resolve(strict=True)
    release_root = under(project, plan["release"])
    receipt = pinned(release_root / "receipt.json", plan["release_sha256"])
    train_manifest = pinned(release_root / "train.jsonl", plan["train_manifest_sha256"])
    media = under(project, release_root / "media/train")
    lock = pinned(under(project, plan["cpu_lock"]), plan["cpu_lock_sha256"])
    ordered = pinned(under(project, plan["ordered_waveforms"]), plan["ordered_waveforms_sha256"])
    output = under(project, plan["output"])
    cache = under(project, output / ("cache-" + arm))
    binds = [f"{path}:{path}:ro" for path in (staging, plan_path, receipt, train_manifest, media, binding, lock, ordered)]
    binds.extend(f"{src}:{dst}:ro" for src, dst in runtime["bind_ro"].items())
    binds.extend([f"{actual}:{alias}:ro", f"{output}:{output}:rw", "/usr/local/hyhal:/opt/hyhal:ro"])
    required_hidden = ("dev.jsonl", "test.jsonl", "media/dev", "media/test")
    isolation = "; ".join("test ! -e " + shlex.quote(str(release_root / path)) for path in required_hidden)
    env = ["env", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "PYTHONNOUSERSITE=1",
           "OMP_NUM_THREADS=1", f"HOME={cache}", f"XDG_CONFIG_HOME={cache}",
           f"MIOPEN_USER_DB_PATH={cache}/miopen-db", f"MIOPEN_CUSTOM_CACHE_DIR={cache}/miopen-cache",
           "PYTHONPATH=" + ":".join(runtime["pythonpath"][:2])]
    payload = ["/usr/bin/python3", "-B", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8",
               str(worker), str(project), str(plan_path), str(binding), str(lock), "--plan-sha", plan_sha,
               "--arm", arm, "--stop", str(stop)]
    return [
        "srun", "--jobid=" + plan["parent"], "--job-name=" + config["labels"][arm],
        "--nodelist=" + plan["node"], "--nodes=1", "--ntasks=1", "--gres=dcu:8",
        "--mem=" + str(config["memory_mib"]) + "M", "--time=" + str(config["minutes"]),
        "--exclusive", "--immediate=20", "--kill-on-bad-exit=1",
        runtime["apptainer"], "exec", "--rocm", "--no-home", "--no-mount", "hostfs,cwd,bind-paths",
        "--bind", ",".join(binds), runtime["container"], "/bin/bash", "-c",
        "set -e; " + isolation + "; source /opt/dtk/env.sh; exec " + shlex.join([*env, *payload]),
    ]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("staging", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--plan-sha", required=True)
    parser.add_argument("--arm", choices=("token-mean", "utterance-mean"), required=True)
    parser.add_argument("--stop", type=int, required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    staging = under(project, args.staging)
    plan = under(project, args.plan)
    print(json.dumps(compile_launch(project, staging, plan, args.plan_sha, args.arm, args.stop)))


if __name__ == "__main__":
    main()
