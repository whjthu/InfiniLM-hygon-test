"""Validate or stage the reviewed Gemma VizWiz 768-update run without submitting Slurm."""

from argparse import ArgumentParser
from datetime import datetime, timedelta
import json
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

from audio_release_preflight import pinned, under
from prepare_gemma_vizwiz768_pilot import placement


def load_pin(project, binding):
    return json.loads(pinned(under(project, binding["path"]), binding["sha256"]).read_bytes())


def validate(project, case):
    if ((case["horizon"], case["checkpoint_interval"], case["minutes"], case["global_batch"]) != (768, 96, 420, 128)
            or case["lr"] != "5e-5" or case["initialization"] != "frozen_base" or len(set(case["nodes"])) != 8
            or case["label"] != "vlm-" + Path(case["output"]).name):
        raise ValueError("The reviewed 768-update recipe and eight-node placement must be used")
    approval = load_pin(project, case["rights"])
    load_pin(project, case["release"])
    runtime = load_pin(project, case["runtime"])
    blind = load_pin(project, case["blind"])
    checkpoint = load_pin(project, case["technical_readback"])
    if (approval["data_use_allowed_for_768_updates"] is not True
            or approval["public_release_or_general_training_authorized"] is not False
            or approval["train_release_receipt_sha256"] != case["release"]["sha256"]
            or any(approval[f"{split}_manifest_sha256"] != case["data_pins"][f"{split}.jsonl"]
                   for split in ("train", "dev"))):
        raise ValueError("Review must bind the complete internal 768-update training usage")
    if (not blind["evaluation_only"] or blind["balance"] != {"answerable": 128, "unanswerable": 128}
            or blind["counts"]["test"]["groups"] != 256 or runtime.get("training_initializer")):
        raise ValueError("The independent blind set is evaluation-only and training must start from the pinned base")
    if (checkpoint["training_step"] != case["technical_readback"]["original_step"]
            or checkpoint["reload_step"] != case["technical_readback"]["step"]
            or [checkpoint[k] for k in ("step", "scheduler_horizon", "rng_zip_integrity", "optimizer_states")]
            != [2, 768, 64, 476] or checkpoint["parameter_update_observed"] is not True):
        raise ValueError("The original two-update validation and independent readback are required")
    for filename, digest in case["source_pins"].items():
        pinned(under(project, filename), digest)
    data = under(project, case["data_root"])
    for filename, digest in case["data_pins"].items():
        pinned(under(data, filename), digest)
    roster = placement(case, project)
    if datetime.fromisoformat(roster["parent_end"]).timestamp() <= datetime.now().timestamp() + timedelta(minutes=423).total_seconds():
        raise ValueError("The parent allocation must cover the 420-minute bound and submit margin")
    output = (project / case["output"]).resolve()
    if not output.is_relative_to(project) or output.exists():
        raise ValueError("The full training output must be a new namespace; never resume the technical run")
    argv = [sys.executable, "-B", str(under(project, case["entry"])), "train", "gemma", str(output), str(project),
            str(under(project, case["runtime"]["path"])), case["parent"], ",".join(case["nodes"]),
            "768", "420", str(case["port"]), case["lr"], "96"]
    if case["command"] != argv:
        raise ValueError("The native argv differs from the exact published formal command")
    return argv, data, output, roster


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "stage"))
    parser.add_argument("project", type=Path)
    parser.add_argument("claim", type=Path)
    parser.add_argument("--claim-sha256", required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    claim = load_pin(project, {"path": args.claim, "sha256": args.claim_sha256})
    argv, data, output, roster = validate(project, claim)
    if args.action == "stage":
        with TemporaryDirectory(prefix=".gemma-formal768-", dir=output.parent) as work:
            staged = Path(work) / "data"
            staged.mkdir()
            for filename, digest in claim["data_pins"].items():
                copyfile(data / filename, staged / filename)
                pinned(staged / filename, digest)
            output.mkdir(mode=0o700)
            staged.rename(output / "data")
    print(json.dumps({"command": argv, "roster": roster, "staged": args.action == "stage",
                      "slurm_submitted": False, "target_updates": 768, "save_interval": 96}, allow_nan=False))


if __name__ == "__main__":
    main()
