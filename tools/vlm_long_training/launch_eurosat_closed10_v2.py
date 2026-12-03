"""Check ownership and dispatch the single-device paired EuroSAT evaluation once."""

from argparse import ArgumentParser
import errno
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

from predict_eurosat_closed10_v2 import digest_file
from score_eurosat_hierarchy_pair import choice, metrics, rows

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dispatch_domain_training_batch import admit, command, slurm_steps, under, write_once


def pinned(path, sha256):
    if digest_file(path) != sha256:
        raise ValueError(f"Frozen input changed: {path}")
    return path


def stage_media(project, claim):
    paths = claim["inputs"]
    plan = json.loads(pinned(under(project, paths["plan"]["path"]), paths["plan"]["sha256"]).read_bytes())
    release = under(project, plan["release"])
    media = under(project, claim["media_view"])
    grouped = {}
    for key, count in (("prompts", claim["rows"]), ("development_prompts", 4)):
        item = paths[key]
        prompts = json.loads(pinned(under(project, item["path"]), item["sha256"]).read_bytes())["prompts"]
        if len(prompts) != count:
            raise ValueError("Isolated image rows depart from the original frozen scope")
        for row in prompts:
            source = under(project, row["image"])
            if source.parent != release or source.suffix != ".jpg" or source.name in grouped:
                raise ValueError("The input to the image view is not a unique pinned release JPEG")
            grouped[source.name] = (source, row["image_sha256"])
    media.parent.mkdir(mode=0o700)
    media.mkdir(mode=0o700)
    total, linked = 0, 0
    for name, (source, sha256) in grouped.items():
        pinned(source, sha256)
        to = media / name
        try:
            os.link(source, to, follow_symlinks=False)
            linked += 1
        except OSError as error:
            if error.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP):
                raise
            with source.open("rb") as original, to.open("xb") as isolated:
                shutil.copyfileobj(original, isolated)
            pinned(to, sha256)
        total += to.stat().st_size
    receipt = {"count": len(grouped), "hard_linked": linked, "bytes": total, "gold_read": False,
               "source_prompts": paths["prompts"]["sha256"], "development_prompts": paths["development_prompts"]["sha256"]}
    write_once(media.parent / "receipt.json", receipt)
    return receipt


def prepare(project, home, claim):
    for name, sha256 in claim["source_files"].items():
        pinned(under(home, name), sha256)
    files = {name: pinned(under(project, item["path"]), item["sha256"])
             for name, item in claim["inputs"].items()}
    plan = json.loads(files["plan"].read_bytes())
    release = under(project, plan["release"])
    for arm, info in claim["adapters"].items():
        if info["training_run"] != plan["training_runs"][arm]:
            raise ValueError("Training run differs from the registered comparison")
        step = info["step"]
        records = command("sacct", "-nP", "-S", claim["accounting_start"], "-j", step,
                          "-o", "JobIDRaw,State,ExitCode").splitlines()
        if [row for row in records if row.startswith(step + "|")] != [step + "|COMPLETED|0:0"]:
            raise ValueError(f"Original training did not close successfully: {step}")
        run = under(project, info["training_run"])
        pinned(run / "train-result.json", info["result_sha256"])
        pinned(run / "submission.json", info["submission_sha256"])
        if any(not (under(project, info["checkpoint"]) / name).is_file() for name in info["members"]):
            raise ValueError(f"Missing original checkpoint files: {step}")
    if claim["cards"] != 1 or len(claim["nodes"]) != 1:
        raise ValueError("Evaluation requires one DCU on the frozen node")
    prior_step = claim["failed_container_attempt"]
    prior_state = command("sacct", "-nP", "-S", claim["accounting_start"], "-j", prior_step,
                          "-o", "JobIDRaw,State,ExitCode").splitlines()
    if [row for row in prior_state if row.startswith(prior_step + "|")] != [prior_step + "|FAILED|1:0"]:
        raise ValueError("The original container attempt must remain recorded as failed")
    parent, label, (node,) = claim["parent"], claim["label"], claim["nodes"]
    prior = command("sacct", "-nP", "-S", claim["accounting_start"], "-j", parent, "-o", "JobIDRaw,JobName%120")
    if (any(row.split("|")[-1].strip() == label for row in prior.splitlines())
            or any(row.get("Name") == label for row in slurm_steps(parent))):
        raise ValueError("A step with this unique label already exists")
    output = under(project, claim["output"])
    if output.exists():
        raise ValueError("The unique output namespace already exists")
    admit(home, dict(claim, cards=8))
    media = under(project, claim["media_view"])
    media_receipt = json.loads((media.parent / "receipt.json").read_bytes())
    if (media_receipt["count"] != claim["rows"] + 4 or media_receipt["source_prompts"] != claim["inputs"]["prompts"]["sha256"]
            or media_receipt["development_prompts"] != claim["inputs"]["development_prompts"]["sha256"]
            or media_receipt["gold_read"] is not False):
        raise ValueError("The explicitly isolated image view differs from the frozen inputs")
    runtime = json.loads(files["runtime"].read_bytes())
    mounts = [
        (home, home, "ro"), (output, output, "rw"), (media, release, "ro"),
        (Path("/opt/hyhal"), Path("/opt/hyhal"), "ro"),
    ]
    required_files = [
        files[name] for name in ("plan", "runtime", "prompts", "development_prompts", "development_receipt")
    ]
    for info in claim["adapters"].values():
        run, checkpoint = (under(project, info[name]) for name in ("training_run", "checkpoint"))
        required_files.extend((run / "train-result.json", run / "submission.json"))
        required_files.extend(checkpoint / name for name in info["members"])
    runtime_dirs = [under(project, name) for name in (runtime["model"], claim["framework"])]
    mounts.extend((path, path, "ro") for path in (*required_files, *runtime_dirs))
    mounts.extend((under(project, folder), Path(target), "ro") for target, folder in claim["read_only_mounts"].items())
    binds = [f"{source}:{target}:{access}" for source, target, access in mounts]
    cache = output / "cache"
    flags = dict(HOME=cache, HF_HOME=cache, XDG_CACHE_HOME=cache, MIOPEN_USER_DB_PATH=cache,
                 MIOPEN_CUSTOM_CACHE_DIR=cache, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1,
                 OMP_NUM_THREADS=1, PYTHONNOUSERSITE=1, PYTHONUNBUFFERED=1,
                 PYTHONPATH=f"/vision:/processor:/swift-runtime/site:{under(project, claim['framework'])}")
    shell = "set -e; source /opt/dtk/env.sh; exec " + shlex.join([
        "env", *(f"{key}={value}" for key, value in flags.items()),
        "python3", "-B", str(home / "tools/vlm_long_training/predict_eurosat_closed10_v2.py"), "predict",
        str(project), str(files["plan"]), str(files["runtime"]), str(output / "evaluation-scope.json"),
        str(files["prompts"]), str(output / "predictions"),
        "--development-prompts", str(files["development_prompts"]),
        "--development-receipt", str(files["development_receipt"]),
    ])
    argv = [
        "srun", f"--jobid={parent}", "--nodes=1", "--ntasks=1", "--exact", "--immediate=12",
        "--kill-on-bad-exit=1", f"--nodelist={node}", f"--mem={claim['memory_MiB']}M",
        "--gres=dcu:1", f"--time={claim['minutes']}", f"--job-name={label}",
        "env", "-u", "APPTAINER_BIND", "-u", "APPTAINER_BINDPATH", "-u", "APPTAINER_MOUNT",
        "-u", "SINGULARITY_BIND", "-u", "SINGULARITY_BINDPATH", "-u", "SINGULARITY_MOUNT",
        "/public/software/apps/apptainer/1.3.4/bin/apptainer", "exec", "--rocm",
        "--no-mount", "home,cwd,hostfs,bind-paths",
        "--bind", ",".join(binds), str(under(project, claim["container"])), "/bin/bash", "-c", shell,
    ]
    return output, argv


def submit(home, claim_path, claim, output, argv):
    # Creating the unique output directory is a single-filesystem launch guard.
    output.mkdir(mode=0o700)
    (output / "cache").mkdir(mode=0o700)
    scope = {f"{name}_sha256": claim["inputs"][name]["sha256"]
             for name in ("plan", "runtime", "prompts", "development_prompts", "development_receipt")}
    scope.update(request_kind="development_then_full_closed10_holdout", rows=claim["rows"],
                 parent=claim["parent"], adapters=claim["adapters"])
    write_once(output / "evaluation-scope.json", scope)
    write_once(output / "intent.json", {"claim_sha256": digest_file(claim_path), "argv": argv,
                                         "scope_sha256": digest_file(output / "evaluation-scope.json")})
    admit(home, dict(claim, cards=8))
    with (output / "supervisor.log").open("xb") as stream:
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream,
                                start_new_session=True, cwd="/", env=dict(os.environ, TZ="UTC", LC_ALL="C"))
    write_once(output / "supervisor.json", {"pid": proc.pid})
    for _ in range(8):
        matches = [row for row in slurm_steps(claim["parent"]) if row.get("Name") == claim["label"]]
        if matches:
            row, = matches
            receipt = {"step": row["StepId"], "state": row["State"], "tres": row["TRES"],
                       "node": row["NodeList"], "pid": proc.pid}
            write_once(output / "job-receipt.json", receipt)
            return receipt
        if proc.poll() is not None:
            break
        time.sleep(1)
    return {"state": "NATIVE_STEP_UNCONFIRMED", "supervisor_rc": proc.poll(), "pid": proc.pid}


def score(project, home, claim):
    output = under(project, claim["output"])
    predictions = output / "predictions"
    receipt = json.loads((predictions / "native-receipt.json").read_bytes())
    step = receipt["step"]
    if (step.split(".")[0] != claim["parent"] or receipt["rows"] != claim["rows"] or receipt["model_loads"] != 1
            or receipt["gold_read"] is not False or receipt["development"] != dict.fromkeys(("base", "flat", "hierarchy"), 4)):
        raise ValueError("Original one-load and development/holdout execution receipt is invalid")
    accounting = command("sacct", "-nP", "-S", claim["accounting_start"], "-j", step,
                         "-o", "JobIDRaw,JobName%120,State,ExitCode,AllocTRES")
    lines = [line.split("|") for line in accounting.splitlines() if line.startswith(step + "|")]
    if (len(lines) != 1 or lines[0][:4] != [step, claim["label"], "COMPLETED", "0:0"]
            or "gres/dcu=1" not in lines[0][4].split(",")):
        raise ValueError("The original one-DCU evaluation did not close successfully")
    manifest_file = pinned(predictions / "holdout/predictions.json", receipt["holdout_prediction_sha256"])
    manifest = json.loads(manifest_file.read_bytes())
    for arm, ref in manifest["arms"].items():
        info = claim["adapters"][arm]
        if ref["training_run"] != info["training_run"] or ref["adapter_sha256"] != info["members"]["adapter_model.safetensors"]:
            raise ValueError("Prediction manifest does not identify the original adapter checkpoint")
    base = rows(pinned(predictions / "holdout/base.jsonl", receipt["base_prediction_sha256"]).read_bytes(), "id")
    sealed = {}
    for name in ("plan", "prompts", "blocks", "seal_receipt"):
        info = claim["inputs"][name]
        sealed[name] = pinned(under(project, info["path"]), info["sha256"])
    gate = output / "score"
    gate.mkdir(mode=0o700)
    for name in ("prompts", "blocks", "seal_receipt"):
        with (gate / sealed[name].name).open("xb") as stream:
            stream.write(sealed[name].read_bytes())
    original = pinned(home / "tools/vlm_long_training/score_eurosat_hierarchy_pair.py",
                      claim["source_files"]["tools/vlm_long_training/score_eurosat_hierarchy_pair.py"])
    subprocess.run([sys.executable, "-B", str(original), "score", str(project), str(sealed["plan"]), str(gate),
                    "--predictions", str(manifest_file)], check=True, timeout=240)
    plan = json.loads(sealed["plan"].read_bytes())
    prompts = {row["id"]: row for row in json.loads(sealed["prompts"].read_bytes())["prompts"]}
    gold = rows(pinned(under(project, plan["release"]) / "gold.private.jsonl",
                       plan["frozen_files"]["gold.private.jsonl"]).read_bytes(), "id")
    if base.keys() != prompts.keys() or any(row["adapter_sha256"] != manifest["base_model_sha256"] for row in base.values()):
        raise ValueError("The supplemental bare-base rows differ from the fixed manifest")
    write_once(gate / "bare-base-score.json", {"step": step, "rows": len(prompts),
                "metrics": metrics([(gold[k]["label"], *choice(base[k], row)) for k, row in prompts.items()], plan["taxonomy"]),
                "base_sha256": manifest["base_model_sha256"], "base_predictions_sha256": receipt["base_prediction_sha256"]})
    return {"state": "SCORED", "step": step, "output": str(gate),
            "paired_score_sha256": digest_file(gate / "paired-score.json"),
            "bare_base_score_sha256": digest_file(gate / "bare-base-score.json")}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("home", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--submit", action="store_true")
    action.add_argument("--score", action="store_true")
    action.add_argument("--stage-media", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    home = under(project, args.home)
    claim_path = home / "claim.json"
    claim = json.loads(claim_path.read_bytes())
    if args.stage_media:
        print(json.dumps(stage_media(project, claim)))
        return
    if args.score:
        print(json.dumps(score(project, home, claim)))
        return
    output, argv = prepare(project, home, claim)
    result = (submit(home, claim_path, claim, output, argv) if args.submit else
              {"state": "PREFLIGHT_ONLY", "argv": argv, "output": str(output), "cards": claim["cards"]})
    print(json.dumps(result))


if __name__ == "__main__":
    main()
