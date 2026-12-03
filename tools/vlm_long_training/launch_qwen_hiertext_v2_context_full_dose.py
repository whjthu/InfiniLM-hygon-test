"""Run the first exact HierText v2 matched arm on the previously qualified eight-card path."""

from argparse import ArgumentParser
import json
from math import isfinite
from pathlib import Path
import shlex
import sys

import launch_qwen_hiertext_v2_matched_pilot as pilot


USE = "control/multimodal-data-observation/usage-audits/qwen-hiertext-v2-matched-context-strict-full-dose-use-v1.json"
USE_PIN = "2755aefba05f11a976cab0f581d3f38e3b2196d2cf1352278e6667f486ab7e5d"
PILOT = "incoming/qwen-hiertext-v2-paired-dtk-native-pilot-strict-v3/claim.json"
PILOT_PIN = "70f02af248fb49a54bfb174d9a94af49aba1e22a3f335982dcb43814c4f8b691"
PILOT_INITIAL = "6a0f8a93c32e6857385411d604041ab4d4a34af0ea049d6df4cd6570f2a29de4"
LABEL = "qwen-hiertext-v2-context-native-640-full-dose-v1"


def validate_use(project, original):
    use = pilot.read(pilot.pinned(project / USE, USE_PIN))
    dose = use["dose"]
    if (use["formal_training_authorized"] is not True or use["internal_research_full_dose_authorized"] is not True
            or use["blind_inputs_authorized_for_training"] is not False or use["public_release_authorized"] is not False
            or dose["arms"] != ["context", "crop"] or dose["global_batch"] != 128 or dose["updates_per_arm"] != 640
            or dose["peak_dcus"] < 8 or dose["sample_presentations_per_arm"] != 81920
            or dose["scheduling"] != "sequential arms, fixed data and sampler order"):
        raise ValueError("The fixed first-arm recipe does not match its exact internal-use evidence")
    data = use["frozen_training"]
    folder = project / original["input"]
    receipt = pilot.read(pilot.pinned(folder / "input-receipt.json", original["input_receipt_sha256"]))
    if (Path(data["paired_receipt_path"]) != folder / "input-receipt.json"
            or data["paired_receipt_sha256"] != original["input_receipt_sha256"]
            or any(receipt["files"].get(name) != sha for name, sha in data["views"].items())):
        raise ValueError("The approved paired dataset does not match the actual processing receipt")
    for arm, training, reader in (("context", "1103606.7659", "1103606.7674"),
                                  ("crop", "1103606.7662", "1103606.7675")):
        cp2 = use["checkpoint_evidence"][arm]
        folder = project / original["arms"][arm]["output"]
        if Path(cp2["path"]) != folder / "independent-cp2.json" or cp2["slurm_step"] != training:
            raise ValueError("The original independent CP2 comparison differs")
        record = pilot.read(pilot.pinned(Path(cp2["path"]), cp2["sha256"]))
        pilot.pinned(folder / "training-scope.json", cp2["training_scope_sha256"])
        delta = pilot.read(folder / "parameter-update.json")
        if (record["step"] != training or record["updates"] != 2 or not record["restoration_inputs_present"]
                or delta["initial_sha256"] != PILOT_INITIAL or delta["global_step"] != 2
                or delta["final_sha256"] == delta["initial_sha256"]):
            raise ValueError("The original exact initialization and CP2 witnesses do not agree")
        from dispatch_domain_training_batch import command

        rows = command("sacct", "-nP", "--duplicates", "-S", original["accounting_start"], "-j", training + "," + reader,
                       "-o", "JobIDRaw,State,ExitCode,AllocTRES").splitlines()
        for step, require_gpu in ((training, True), (reader, False)):
            actual, = [r.split("|") for r in rows if r.startswith(step + "|")]
            if actual[:3] != [step, "COMPLETED", "0:0"] or ("gres/dcu=8" in actual[3].split(",")) != require_gpu:
                raise ValueError("Missing successful native eight-card pilot or independent CPU CP2 terminal")


def prepare(project, home, callback_sha, node, port):
    sys.path.insert(0, str(home / "tools"))
    # This exact prior claim is discovered on shared storage, where its bytes were independently observed.
    original = pilot.read(pilot.pinned(project / PILOT, PILOT_PIN))
    validate_use(project, original)
    callback = pilot.pinned(home / "tools/vlm_long_training/hiertext_full_dose_progress.py", callback_sha)
    placement = {"node": node, "port": port, "label": LABEL, "output": "results/" + LABEL}
    claim = {**original, "minutes": 2400, "arms": {**original["arms"], "context": placement}}
    output, scope = pilot.prepare(project, home, claim, "context")
    scope["train"][scope["train"].index("--external_plugins") + 1] = str(callback)
    scope["train"][scope["train"].index("--callbacks") + 1] = "hiertext_full_dose"
    shell_prefix = "set -e; source /opt/dtk/env.sh; exec "
    original_shell = scope["argv"][-1]
    if not original_shell.startswith(shell_prefix):
        raise ValueError("The frozen strict DTK training container wrapper changed")
    tokens = shlex.split(original_shell.removeprefix(shell_prefix))
    pilot_env = "VLM_VALIDATION_UPDATES=2"
    if tokens.count(pilot_env) != 1:
        raise ValueError("The original pilot stop is no longer represented as the exact environment field")
    tokens[tokens.index(pilot_env)] = "HIERTEXT_ORIGINAL_ADAPTER_INITIAL_SHA256=" + PILOT_INITIAL
    scope["argv"][-1] = shell_prefix + shlex.join(tokens)
    scope.update({"updates": 640, "planned_sample_presentations": 81920, "full_dose_use_sha256": USE_PIN,
                  "formal_callback_sha256": callback_sha, "first_arm_only": True,
                  "resume_from": None, "blind_scope_mounted": False})
    return output, scope


def readback(project, home):
    sys.path.insert(0, str(home / "tools"))
    from dispatch_domain_training_batch import command

    run = project / "results" / LABEL
    step = pilot.read(run / "submission.json")["step"]
    device = pilot.read(run / "device-witness.json")
    account = command("sacct", "-nP", "--duplicates", "-S", "2026-12-03T00:00:00", "-j", step,
                      "-o", "JobIDRaw,JobName%120,State,ExitCode,AllocTRES").splitlines()
    status, = [r.split("|") for r in account if r.startswith(step + "|")]
    if (status[:4] != [step, LABEL, "COMPLETED", "0:0"] or "gres/dcu=8" not in status[4].split(",")
            or device["step"] != step or not device["private_files_absent"]):
        raise ValueError("The original first arm has no qualifying terminal device receipt")
    plan = pilot.read(run / "formal-dose-sampler.json")
    if (plan["horizon"], plan["update_batch"], plan["initial_adapter_sha256"], plan["warmup_steps"], plan["scheduler"]) != (
            640, 128, PILOT_INITIAL, 20, "cosine"):
        raise ValueError("The executed full-dose schedule or initializer differs")
    exposures = [json.loads(row) for row in (run / "exposures.jsonl").read_text().splitlines()]
    if len(exposures) != 640 or any(row["global_step"] != i or row["actual_samples"] != 128
                                   or row["cumulative_presentations"] != i * 128 for i, row in enumerate(exposures, 1)):
        raise ValueError("The optimizer updates did not deliver 81,920 exact sample presentations")
    losses = [json.loads(row) for row in (run / "loss.jsonl").read_text().splitlines()]
    train = [row for row in losses if "loss" in row]
    if [row["global_step"] for row in train] != list(range(1, 641)) or any(not isfinite(row["loss"]) for row in train):
        raise ValueError("The formal training losses are incomplete or invalid")
    delta = pilot.read(run / "parameter-update.json")
    if (delta["global_step"] != 640 or delta["started_global_step"] != 0
            or delta["initial_sha256"] != PILOT_INITIAL or delta["final_sha256"] == PILOT_INITIAL):
        raise ValueError("The final parameter witness does not reach original dose")
    ckpt = run / "model-output/checkpoint-640"
    if pilot.read(ckpt / "trainer_state.json")["global_step"] != 640:
        raise ValueError("The terminal checkpoint does not match the final optimizer step")
    names = ["adapter_model.safetensors", "adapter_config.json", "trainer_state.json", "optimizer.pt", "scheduler.pt",
             *(f"rng_state_{rank}.pth" for rank in range(8))]
    report = {"step": step, "arm": "context", "checkpoint": str(ckpt), "updates": 640, "actual_sample_presentations": 81920,
              "sampler_plan_sha256": pilot.sha(run / "formal-dose-sampler.json"), "exposures_sha256": pilot.sha(run / "exposures.jsonl"),
              "independent_effect_scored": False, "checkpoint_members": {name: pilot.sha(ckpt / name) for name in names}}
    pilot.write(run / "independent-full-dose-terminal.json", report)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("home", type=Path)
    parser.add_argument("--callback-sha", required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--port", type=int, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--readback", action="store_true")
    args = parser.parse_args()
    if args.readback:
        result = readback(args.project, args.home)
    else:
        out, scope = prepare(args.project, args.home, args.callback_sha, args.node, args.port)
        result = pilot.submit(out, scope) if args.submit else {"state": "PREFLIGHT_ONLY", **scope}
    print(json.dumps(result, sort_keys=True, allow_nan=False))
