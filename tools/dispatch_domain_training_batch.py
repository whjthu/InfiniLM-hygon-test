"""Stage, submit and reconcile an explicit batch of independent domain training runs."""

from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_once(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError("Previously frozen JSON differs")
    else:
        write_once(path, value)


def under(project, name):
    path = (project / name).resolve()
    if not path.is_relative_to(project) or path == project:
        raise ValueError("Scope is outside the shared project")
    return path


def command(*args, timeout=22):
    return subprocess.check_output(args, text=True, timeout=timeout)


def slurm_fields(line):
    return dict(field.split("=", 1) for field in line.split() if "=" in field)


def slurm_steps(parent):
    return [slurm_fields(line) for line in command("scontrol", "show", "step", "-o", parent).splitlines()]


def hostnames(value):
    return set(command("scontrol", "show", "hostnames", value).splitlines())


class ResourcesBusy(ValueError):
    """The owned, usable layout is currently occupied by a GPU step."""


def validate_allocation(home, case):
    parent, nodes = case["parent"], set(case["nodes"])
    if not parent.isdecimal() or not nodes or len(nodes) != len(case["nodes"]) or case["cards"] != 8 * len(nodes):
        raise ValueError("Invalid exact Slurm roster or card count")
    for name in ("user-slurm-node-holds.json", "infiniops-slurm-node-hold.json"):
        hold = read(home / "node-holds" / name)
        if hold["state"] != "RELEASED_BY_USER" and nodes.intersection(hold["nodes"]):
            raise ValueError("At least one node is reserved")
    job = slurm_fields(command("env", "TZ=UTC", "LC_ALL=C", "scontrol", "show", "job", "-o", parent))
    if (job["JobState"] != "RUNNING" or not job.get("UserId", "").endswith(f"({os.getuid()})")
            or not nodes <= hostnames(job["NodeList"])):
        raise ValueError("Requested nodes are outside the active allocation")
    end_text = job.get("EndTime", "")
    if case.get("minutes") and end_text.upper() != "UNLIMITED":
        ends = datetime.fromisoformat(end_text)
        if ends.tzinfo is None:
            ends = ends.replace(tzinfo=timezone.utc)
        if ends < datetime.now(timezone.utc) + timedelta(minutes=case["minutes"]):
            raise ValueError("The active Slurm allocation expires before the requested training window")
    statuses = [slurm_fields(line) for line in command("scontrol", "show", "node", "-o", ",".join(sorted(nodes))).splitlines()]
    if {s["NodeName"] for s in statuses if s["State"] in {"ALLOCATED", "MIXED"}} != nodes:
        raise ValueError("Selected nodes are not available for a new step")


def admit(home, case):
    validate_allocation(home, case)
    parent, nodes = case["parent"], set(case["nodes"])
    for step in slurm_steps(parent):
        if (step.get("State") in {"RUNNING", "CONFIGURING", "PENDING", "COMPLETING", "TIMEOUT"}
                and re.search(r"(?:^|,)gres/dcu=[1-9][0-9]*(?:,|$)", step.get("TRES", ""))
                and nodes & hostnames(step["NodeList"])):
            raise ResourcesBusy("所需节点已有运行中或待对账的 GPU 步骤。")


def inspect_step(project, entry):
    case = entry["case"]
    output = under(project, case["output"])
    receipt = output / "submission.json"
    result = {"output": case["output"], "goal": case["goal"], "cards": case["cards"], "steps": case["steps"]}
    if receipt.is_file():
        step = read(receipt)["step"]
        if not re.fullmatch(re.escape(case["parent"]) + r"\.[0-9]+", step):
            raise ValueError("Submission does not match the claimed parent allocation")
        result["step"] = step
        matches = [r for r in slurm_steps(case["parent"]) if r.get("StepId") == step]
        if len(matches) == 1:
            result.update(slurm_state=matches[0]["State"], allocated_tres=matches[0].get("TRES"))
        flow = output / "flow-state.json"
        if flow.is_file():
            result["flow"] = {r["name"]: r["state"] for r in read(flow)["steps"]}
    return result


def output_started(output, trainer):
    if trainer == "gemma":
        return any((output / name).exists() for name in ("launch-attempt.json", "submission.json", "model-output"))
    return output.exists()


def stage(project, home, cases):
    entries = {}
    for key, case in cases.items():
        output = under(project, case["output"])
        if output_started(output, case["trainer"]):
            raise ValueError("Output already exists")
        source = under(project, case["source"])
        for name, expected in case["source_files"].items():
            if digest(under(source, name)) != expected:
                raise ValueError(f"Frozen source differs: {name}")
        if case["trainer"] == "minicpm":
            original = under(project, case["template_recipe"])
            if digest(original) != case["template_recipe_sha256"]:
                raise ValueError("Original training recipe changed")
            run = under(project, case["run"])
            receipt = run / "dataset/receipt.json"
            if digest(receipt) != case["dataset_sha256"] or read(receipt)["rows"] != case["rows"]:
                raise ValueError("Dataset does not match the published identity")
            recipe = read(original)
            recipe.update({k: case[k] for k in ("parent", "nodes", "steps", "save_steps", "minutes", "port")})
            recipe.pop("resume_from", None)
            recipe.pop("init_adapter", None)
            if "init_adapter" in case:
                recipe["init_adapter"] = case["init_adapter"]
            if "learning_rate" in case:
                recipe["learning_rate"] = case["learning_rate"]
            if "pilot_updates" in case:
                if case["production_inventory"]:
                    raise ValueError("An early-stop pilot cannot enter production inventory")
                recipe["pilot_updates"] = case["pilot_updates"]
                recipe["pilot_global_batch"] = case["global_batch"]
                if case.get("pilot_train_only") is True:
                    recipe["pilot_train_only"] = True
            recipe["data_contract"] = {"receipt_sha256": case["dataset_sha256"], "minimum_rows": case["rows"],
                                       "minimum_training_groups": case["groups"]["train"]}
            cfg = home / f"{key}-recipe.json"
            freeze(cfg, recipe)
            recipe_sha = digest(cfg)
            pre = run / f"successor-preflight-{recipe_sha}.json"
            base = [sys.executable, "-B", str(source / "gen_long_training/minicpm.py")]
            shared_flags = ["--config-sha256", recipe_sha, "--code-sha256", case["source_files"]["gen_long_training/minicpm.py"],
                            "--progress-sha256", case["source_files"]["gen_long_training/minicpm_progress.py"],
                            "--dataset-code-sha256", case["source_files"]["gen_long_training/dataset.py"]]
            shared_args = [str(cfg), str(run), str(output), str(project)]
            if not pre.is_file():
                command(*base, "preflight", *shared_args, str(pre), *shared_flags)
            checked = read(pre)
            if (checked["nodes"] != case["nodes"] or checked["parent"] != case["parent"]
                    or checked["data_sha256"] != case["dataset_sha256"]):
                raise ValueError("Saved MiniCPM preflight differs from the claim")
            argv = [*base, "launch", *shared_args, str(output / "result.json"), *shared_flags]
        elif case["trainer"] == "gemma":
            run = under(project, case["run"])
            if run != output or len(case["nodes"]) not in {1, 2, 4, 8, 16}:
                raise ValueError("Prepared Gemma scope requires its own staged run and a supported node count")
            data_receipt = run / "data/data.json"
            if digest(data_receipt) != case["dataset_sha256"] or read(data_receipt)["rows"] != case["rows"]:
                raise ValueError("Prepared Gemma dataset differs from the published identity")
            runtime = run / "runtime.json"
            if digest(runtime) != case["runtime_sha256"]:
                raise ValueError("Gemma runtime differs from the published identity")
            launch = source / "tools/vlm_long_training/launch.py"
            shared_args = ["gemma", str(run), str(project), str(runtime)]
            common = [sys.executable, "-B", str(launch)]
            command(*common, "preflight", *shared_args, str(len(case["nodes"])), str(case["steps"]),
                    case["learning_rate"], timeout=120)
            pre = run / "preflight.json"
            checked = read(pre)
            if "global_batch" in case and "global_batch" in checked and checked["global_batch"] != case["global_batch"]:
                raise ValueError("Effective batch differs from the reviewed Gemma recipe")
            argv = [*common, "train", *shared_args, case["parent"], ",".join(case["nodes"]), str(case["steps"]),
                    str(case["minutes"]), str(case["port"]), case["learning_rate"], str(case["save_steps"])]
        elif case["trainer"] == "qwen":
            run = under(project, case["run"])
            worker = under(project, case["worker_source"])
            if any(digest(under(worker, p)) != h for p, h in case["worker_source_files"].items()):
                raise ValueError("Qwen worker source differs from the claim")
            argv = [sys.executable, "-B", str(source / "tools/m01_bootstrap_trace.py"), "--project", str(project),
                    "--data", str(run), "--run", str(output), "--source", str(worker), "--parent", case["parent"],
                    "--nodes", *case["nodes"], "--steps", str(case["steps"]), "--minutes", str(case["minutes"]),
                    "--port", str(case["port"])]
            if "learning_rate" in case:
                argv.extend(("--learning-rate", str(case["learning_rate"])))
            if "dataset_contract" in case:
                contract = under(project, case["dataset_contract"])
                if digest(contract) != case["dataset_contract_sha256"]:
                    raise ValueError("Frozen Qwen dataset contract differs from the review")
                argv.extend(("--dataset-contract", str(contract)))
            checked = json.loads(command(*argv, "--preflight-only", timeout=75))
            if (checked["data_manifest_sha256"] != case["dataset_sha256"] or checked["rows"] != case["rows"]
                    or checked["nodes"] != case["nodes"]
                    or "learning_rate" in case and checked.get("learning_rate") != case["learning_rate"]):
                raise ValueError("Qwen data or placement differs from the claim")
            pre = home / f"{key}-preflight.json"
            freeze(pre, checked)
        elif case["trainer"] == "sdxl":
            base = [sys.executable, "-B", str(source / "sdxl_long_training/launch.py")]
            manifest = under(project, case["manifest"])
            if digest(manifest) != case["dataset_sha256"]:
                raise ValueError("Original published SDXL manifest changed")
            args = [str(project), str(output), str(under(project, case["run"])), str(manifest),
                    "--manifest-sha", case["dataset_sha256"], "--parent", case["parent"], "--nodes", *case["nodes"],
                    "--scope", "pilot", "--steps", str(case["steps"]), "--save-steps", str(case["save_steps"]),
                    "--minutes", str(case["minutes"]), "--port", str(case["port"]), "--learning-rate", str(case["learning_rate"])]
            if "resolution" in case:
                args.extend(("--resolution", str(case["resolution"])))
            plan = json.loads(command(*base, "plan", *args))
            pre = home / f"{key}-plan.json"
            freeze(pre, plan)
            argv = [*base, "execute", *args]
        else:
            raise ValueError("Unknown trainer")
        entries[key] = dict(case=case, argv=argv, preflight=str(pre), preflight_sha256=digest(pre))
    return entries


def dispatch(project, home, entries, commit):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Expected a published Git commit")
    results = {}
    for key, entry in entries.items():
        case = entry["case"]
        try:
            if (home / f"{key}-intent.json").exists() or output_started(under(project, case["output"]), case["trainer"]):
                results[key] = {"state": "ORIGINAL_SCOPE_EXISTS", **inspect_step(project, entry)}
                continue
            if digest(under(project, entry["preflight"])) != entry["preflight_sha256"]:
                raise ValueError("Preflight differs from the reviewed bytes")
            source = under(project, case["source"])
            if any(digest(under(source, p)) != h for p, h in case["source_files"].items()):
                raise ValueError("Reviewed trainer source changed after preflight")
            if case["trainer"] == "gemma":
                run = under(project, case["run"])
                if (digest(run / "data/data.json") != case["dataset_sha256"]
                        or digest(run / "runtime.json") != case["runtime_sha256"]):
                    raise ValueError("Gemma staged data or runtime changed after preflight")
            if case["trainer"] == "qwen":
                worker = under(project, case["worker_source"])
                run = under(project, case["run"])
                if (any(digest(under(worker, p)) != h for p, h in case["worker_source_files"].items())
                        or digest(run / "data/data.json") != case["dataset_sha256"]
                        or ("dataset_contract" in case
                            and digest(under(project, case["dataset_contract"])) != case["dataset_contract_sha256"])):
                    raise ValueError("Qwen worker or data changed after preflight")
            admit(home, case)
            write_once(home / f"{key}-intent.json", {"commit": commit, **entry})
            with (home / f"{key}.log").open("xb") as log:
                proc = subprocess.Popen(entry["argv"], cwd=project, stdin=subprocess.DEVNULL, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
            results[key] = {"state": "LAUNCHER_STARTED", "pid": proc.pid}
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            results[key] = {"state": "DISPATCH_ERROR", "reason": str(error)}
    return results


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("stage", "dispatch", "status"))
    p.add_argument("project", type=Path)
    p.add_argument("home")
    p.add_argument("claim")
    p.add_argument("--claim-sha256", required=True)
    p.add_argument("--plan-sha256")
    p.add_argument("--published-commit", default="")
    p.add_argument("--case", help="Stage, dispatch or inspect one case independently from a published batch")
    a = p.parse_args()
    project = a.project.resolve(strict=True)
    home, claim_file = under(project, a.home), under(project, a.claim)
    if digest(claim_file) != a.claim_sha256:
        raise ValueError("Batch claim differs")
    claim = read(claim_file)
    cases = claim["jobs"]
    expected_holds = {"user-slurm-node-holds.json", "infiniops-slurm-node-hold.json"}
    if set(claim["node_hold_sha256"]) != expected_holds or any(
            digest(home / "node-holds" / name) != sha for name, sha in claim["node_hold_sha256"].items()):
        raise ValueError("Reservation snapshots differ from the published claim")
    if not all(re.fullmatch(r"[a-z][a-z0-9_-]{0,35}", key) for key in cases):
        raise ValueError("Invalid scope name")
    nodes = [n for c in cases.values() for n in c["nodes"]]
    if len(nodes) != len(set(nodes)):
        raise ValueError("The explicit batch contains overlapping owners")
    if a.case is not None:
        if a.case not in cases:
            raise ValueError("The requested case is not in the published claim")
        cases = {a.case: cases[a.case]}
    plan = home / (f"{a.case}-independent-admission-plan.json" if a.case else "admission-plan.json")
    if a.action == "stage":
        entries = stage(project, home, cases)
        freeze(plan, entries)
        result = {"plan_sha256": digest(plan), "jobs": {key: {"preflight_sha256": value["preflight_sha256"],
                   "cards": value["case"]["cards"]} for key, value in entries.items()}}
    else:
        if digest(plan) != a.plan_sha256:
            raise ValueError("Admission plan bytes differ from staging")
        entries = read(plan)
        if {key: entry["case"] for key, entry in entries.items()} != cases:
            raise ValueError("Admission plan does not match the batch claim")
        if a.action == "dispatch":
            result = dispatch(project, home, entries, a.published_commit)
        else:
            result = {key: inspect_step(project, entry) for key, entry in entries.items()}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
