"""Admit and submit a single checkpoint comparison using the known Qwen runtime."""

from argparse import ArgumentParser
import json
from pathlib import Path
import os
import shlex
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dispatch_domain_training_batch import admit, command, slurm_steps
from qwen_textocr_eval import digest, emit, frozen_checkpoint, pin, placement


def verify_holdout(project, claim):
    prompts = json.loads(pin(project / claim["prompts"], claim["prompts_sha256"]).read_bytes())["rows"]
    groups = {row["group"] for row in prompts}
    if (len(groups) != claim["image_groups"] or len(prompts) != claim["questions"]
            or any(Path(row["image"]).stem != row["group"] for row in prompts)):
        raise ValueError("TextVQA image identities differ from the sealed holdout")
    checked = {}
    for split, source in claim["exposure_manifests"].items():
        path = pin(project / source["path"], source["sha256"])
        with path.open("rb") as stream:
            exposure = {Path(image).stem for line in stream for image in json.loads(line)["images"]}
        if not exposure or exposure & groups:
            raise ValueError(f"Missing or overlapping image groups in {split}")
        checked[split] = len(exposure)
    return checked


def reference_runtime(project, claim, out, home):
    runtime = json.loads(pin(project / claim["runtime_manifest"], claim["runtime_sha256"]).read_bytes())
    for path in claim["runtime_file_pins"].values():
        pin(project / path["path"], path["sha256"])
    image = project / runtime["container"]
    if not image.is_dir():
        raise ValueError("The frozen Apptainer sandbox is absent")
    binds = [
        f"{project}:{project}:ro", f"{out}:{out}:rw", "/opt/hyhal:/opt/hyhal:ro",
        f"{project / claim['processor']}:/processor:ro", f"{project / claim['vision']}:/vision:ro",
        f"{project / claim['swift']}:/swift-runtime:ro",
    ]
    env = dict(
        HOME=out / "cache", HF_HOME=out / "cache", MIOPEN_USER_DB_PATH=out / "cache",
        MIOPEN_CUSTOM_CACHE_DIR=out / "cache", HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1,
        OMP_NUM_THREADS=1, PYTHONNOUSERSITE=1,
        PYTHONPATH=f"/vision:/processor:/swift-runtime/site:{project / claim['framework']}",
    )
    env_args = ["env", *(f"{k}={v}" for k, v in env.items())]
    container = ["/public/software/apps/apptainer/1.3.4/bin/apptainer", "exec", "--rocm",
                 "--no-home", "--bind", ",".join(binds), str(image), "/bin/bash", "-c"]
    return container, "set -e; source /opt/dtk/env.sh; exec " + shlex.join(env_args)


def dispatch(project, home, claim, *, claim_filename="claim.json"):
    node, = claim["nodes"]
    parent, label = claim["parent"], claim["label"]
    if claim["cards"] != 1 or len(claim["source_files"]) < 4:
        raise ValueError("Expected the reviewed single-device runtime")
    for rel, expected in claim["source_files"].items():
        pin(home / rel, expected)
    training_step = claim["training_step"]
    accounting = command("sacct", "-nP", "-j", training_step, "-o", "JobIDRaw,State,ExitCode").splitlines()
    if [row for row in accounting if row.startswith(training_step + "|")] != [training_step + "|COMPLETED|0:0"]:
        raise ValueError("The exact source training step has no successful terminal accounting")
    if frozen_checkpoint(project, dict(claim, adapter_sha256=claim["adapter"])) != (project / claim["checkpoint"]).resolve():
        raise ValueError("The launch claim and training receipt specify different candidate checkpoints")
    for name, expected in claim["model_pins"].items():
        pin(project / claim["model"] / name, expected)
    exposure = verify_holdout(project, claim)
    out = project / claim["output"]
    prior = command("sacct", "-nP", "-S", claim["accounting_start"], "-j", parent, "-o", "JobIDRaw,JobName%100")
    if any(line.split("|")[-1].strip() == label for line in prior.splitlines()):
        raise ValueError("Matching step already exists in Slurm accounting")
    admit(home, dict(claim, cards=8))
    placement(claim)
    container, prefix = reference_runtime(project, claim, out, home)
    out.mkdir()
    (out / "cache").mkdir()
    base = ["srun", f"--jobid={parent}", "--nodes=1", "--ntasks=1", "--exact", "--immediate=12",
            "--kill-on-bad-exit=1", f"--nodelist={node}", f"--mem={claim['memory_MiB']}M"]
    probe = [*base, "--gres=none", "--time=4", f"--job-name={label}-imports", *container,
             prefix + " " + shlex.join(["python3", "-B", "-c", "import sys; sys.path.insert(0,"
             + repr(str(home / "tools/vlm_long_training")) + "); import qwen_textvqa_reuse_holdout; "
             "from swift.infer_engine import AdapterRequest; from importlib.metadata import version; "
             "assert version('qwen-vl-utils') == '0.0.14'; print('QWEN_RETENTION_IMPORTS_OK')"])]
    checked = subprocess.run(probe, text=True, capture_output=True, timeout=160)
    emit(home / "cpu-probe.json", {"returncode": checked.returncode,
                                  "marker": "QWEN_RETENTION_IMPORTS_OK" in checked.stdout})
    if checked.returncode or "QWEN_RETENTION_IMPORTS_OK" not in checked.stdout:
        raise ValueError("Container import preflight failed: " + checked.stderr[-440:])
    admit(home, dict(claim, cards=8))
    placement(claim)
    worker = home / claim["entrypoint"]
    claim_path = home / claim_filename
    argv = [*base, "--gres=dcu:1", f"--time={claim['minutes']}", f"--job-name={label}", *container,
            prefix + " " + shlex.join(["python3", "-B", str(worker), str(project), str(claim_path)])]
    emit(home / "intent.json", {"argv": argv, "exposure_groups": exposure,
                               "claim_sha256": digest(claim_path)})
    with (home / "supervisor.log").open("xb") as stream:
        supervisor = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream,
                                      start_new_session=True)
    for _ in range(12):
        matching = [r for r in slurm_steps(parent) if r.get("Name") == label]
        if matching:
            row, = matching
            receipt = dict(step=row["StepId"], state=row["State"], tres=row["TRES"], node=node,
                           start=row["StartTime"], output=claim["output"], pid=supervisor.pid)
            emit(home / "native-receipt.json", receipt)
            return receipt
        if supervisor.poll() is not None:
            break
        time.sleep(1)
    receipt = dict(state="NATIVE_STEP_UNCONFIRMED", supervisor_rc=supervisor.poll(), pid=supervisor.pid)
    emit(home / "native-receipt.json", receipt)
    return receipt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("home", type=Path)
    a = parser.parse_args()
    print(json.dumps(dispatch(a.project, a.home, json.loads((a.home / "claim.json").read_bytes()))))


if __name__ == "__main__":
    main()
