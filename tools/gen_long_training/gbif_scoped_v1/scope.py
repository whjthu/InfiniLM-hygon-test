"""Bind the isolated GBIF MiniCPM training view and its external cohort metadata."""

from hashlib import sha256
from pathlib import Path
import json


RUN = "results/minicpm-gbif-three-image-train-dev-v1"
DATA_SHA = "dba6f22716e1e735c95a3659f608dab33e864cb2ef9a7ec07381ba89087f37a9"
PROCESSOR_SHA = "837dd09d17607125a72ee045a3f257c7480c0180487a90ae1554f4ffee9e4532"
HOLDOUT = "datasets/multimodal-releases/gbif-near-species-photo-retrieval-v1/receipt.json"
HOLDOUT_SHA = "49e30af34edadfc61c82d8f0cff4fcc95400759b6e6d5a95f221da318ffd9573"
ROWS = {"train": 4808, "dev": 200, "test": 0}


def read_pinned(path, pin):
    value = path.read_bytes()
    if sha256(value).hexdigest() != pin:
        raise ValueError(f"GBIF source pin changed: {path.name}")
    return json.loads(value)


def triplet_key(images):
    if len(images) != 3 or len(set(images)) != 3 or not all(Path(image).is_absolute() for image in images):
        raise ValueError("Each optimizer sample must identify one reference and two distinct candidates")
    return sha256(json.dumps(images, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def check_config(config):
    data = config.get("data_contract")
    if (len(config["nodes"]) != 1 or config["steps"] != 768 or config["save_steps"] != 96
            or config.get("init_adapter") or config.get("learning_rate") != 0.00002
            or set(config.get("external_blind", {})) != {"receipt", "sha256", "rows", "groups"}
            or config["external_blind"] != {"receipt": HOLDOUT, "sha256": HOLDOUT_SHA, "rows": 127, "groups": 39}
            or not isinstance(config.get("usage"), dict) or set(config["usage"]) != {"path", "sha256"}
            or data != {"receipt_sha256": DATA_SHA, "minimum_rows": ROWS, "minimum_training_groups": 257}):
        raise ValueError("Expected the frozen train/dev-only contract, external holdout metadata, and one-node 768 schedule")
    if "pilot_updates" in config and (config["pilot_updates"] != 2 or config["pilot_global_batch"] != 32):
        raise ValueError("The GBIF qualification is two real updates of global batch 32")
    if "pilot_updates" not in config and set(config.get("qualification", {})) != {"path", "sha256"}:
        raise ValueError("Formal training requires native two-update and independent checkpoint evidence")


def check_data(project, run, config):
    if run != project / RUN:
        raise ValueError("Training must consume the exact isolated GBIF view")
    use = config["usage"]
    use_path = (project / use["path"]).resolve(strict=True)
    if not use_path.is_relative_to((project / "control/multimodal-data-observation/usage-audits").resolve(strict=True)):
        raise ValueError("Use the original project data usage path")
    decision = read_pinned(use_path, use["sha256"])
    expected = {"decision": "authorized_internal_gbif_three_image_sft", "output_view": RUN,
                "dataset_sha256": DATA_SHA, "heldout_receipt_sha256": HOLDOUT_SHA, "heldout_in_worker": False,
                "updates": config.get("pilot_updates", 768), "horizon": 768, "batch": 32, "devices": 8}
    if any(decision.get(key) != value for key, value in expected.items()) or not decision.get("approved_by"):
        raise ValueError("The actual independent GBIF data-use decision does not authorize this dose")
    ready = read_pinned(run / "dataset/receipt.json", DATA_SHA)
    canary = read_pinned(run / "template-canary.json", PROCESSOR_SHA)
    header = read_pinned(project / HOLDOUT, HOLDOUT_SHA)
    if (ready["rows"] != ROWS or ready["groups"]["train"] != 257 or ready["blind_key_opened"] is not False
            or ready["blind_media_written"] is not False or (run / "dataset/test.jsonl").exists()
            or canary["slurm"] != "1103606.7719" or canary["receipt_sha256"] != DATA_SHA
            or canary["token_ids"] != {"A": 32, "B": 33} or len(canary["rows"]) != 4
            or header["counts"]["test"] != {"rows": 127, "groups": 39}):
        raise ValueError("Original training view, independent processor canary or external split metadata changed")
    if "pilot_updates" not in config:
        info = config["qualification"]
        proof_path = (project / info["path"]).resolve(strict=True)
        if not proof_path.is_relative_to(run):
            raise ValueError("Formal qualification evidence must be in the current project view")
        proof = read_pinned(proof_path, info["sha256"])
        if (proof["data_receipt_sha256"] != DATA_SHA or proof["actual_optimizer_updates"] != 2
                or proof["ranks"] != 8 or proof["horizon"] != 768 or proof["actual_rows_per_update"] != [32, 32]
                or proof["training_step"] == proof["independent_read_step"]):
            raise ValueError("Actual native two-update and independent CPU readback must match the saved cohort")
