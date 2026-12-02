"""Archive finished training adapters and a reproducible model card on shared storage."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import file_digest
import json
import math
from pathlib import Path
import re
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory


class ArchiveError(ValueError):
    pass


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def under(root, path):
    result = (root / path).resolve()
    if not result.is_relative_to(root) or result == root:
        raise ArchiveError("Scope must stay below the shared project")
    return result


def archive(project, storage, config, accounting):
    handle = config["slurm_step"]
    if len(accounting) != 1:
        return dict(slurm_step=handle, state="ACCOUNTING_UNAVAILABLE")
    state, exit_status, elapsed = accounting[0]
    if state != "COMPLETED" or exit_status != "0:0":
        return dict(slurm_step=handle, state=state, exit_status=exit_status)
    train = under(project, config["training_dir"])
    checkpoint = under(train, config["checkpoint"])
    target = storage / handle
    steps = config["steps"]
    if (read(train / "submission.json")["step"] != handle
            or read(checkpoint / "trainer_state.json")["global_step"] != steps):
        raise ArchiveError("Checkpoint and completed Slurm step disagree")
    with (train / "loss.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    losses = [row for row in rows if "loss" in row]
    if (len(losses) != steps or any(row["global_step"] != i or not math.isfinite(row["loss"])
                                   for i, row in enumerate(losses, 1))):
        raise ArchiveError("Missing, duplicate or nonfinite training steps")
    witness_kind = config.get("witness_kind", "optimizer-journal")
    if witness_kind == "optimizer-journal":
        witness_path = train / "optimizer-witness.json"
        witness = read(witness_path)
        valid = (witness["actual_updates"] == list(range(1, steps + 1))
                 and witness["initial_adapter_sha256"] != witness["final_adapter_sha256"])
    elif witness_kind in {"swift-terminal-parameter-change", "m01-terminal-parameter-change"}:
        witness_path = train / "parameter-update.json"
        witness = read(witness_path)
        result = read(train / "train-result.json")
        valid = (result["slurm"] == handle and result["step"] == steps
                 and Path(result["checkpoint"]).resolve(strict=True) == checkpoint
                 and result["parameter_update"] == witness)
        if witness_kind == "swift-terminal-parameter-change":
            valid &= (result["phase"] == "target_completed" and witness["started_global_step"] == 0
                      and witness["global_step"] == steps and witness["initial_sha256"] != witness["final_sha256"])
        else:
            valid &= (witness["from_step"] == 0 and witness["to_step"] == steps and witness["before"] != witness["after"])
    else:
        raise ArchiveError("Unrecognized training witness format")
    if not valid:
        raise ArchiveError("Optimizer progress or trainable parameter change cannot be confirmed")
    files = {name: digest(checkpoint / name) for name in ("adapter_config.json", "adapter_model.safetensors")}
    data = under(project, config["dataset_receipt"])
    data_receipt = read(data)
    recipe = under(project, config["recipe"])
    recipe_doc = read(recipe)
    initializer = recipe_doc.get("init_adapter")
    lineage = {}
    if initializer is not None:
        source = read(train / "result.json")["init_adapter_source"]
        if (any(source.get(key) != value for key, value in initializer.items())
                or any(witness.get("init_adapter", {}).get(key) != value for key, value in source.items())):
            raise ArchiveError("Archived adapter initializer differs from the recipe or first-step witness")
        lineage["init_adapter_source"] = source
    elif source := recipe_doc.get("init_adapter_source"):
        loaded = read(train / "adapter-initialization.json")
        if (read(train / "train-result.json").get("init_adapter_source") != source
                or any(loaded.get(key) != value for key, value in source.items())
                or loaded.get("optimizer_initial_entries") != 0 or not loaded.get("matched_tensors")):
            raise ArchiveError("Missing original Gemma adapter initialization evidence")
        lineage["init_adapter_source"] = source
    card = dict(**config, state="ARCHIVED", observed_at=datetime.now(timezone.utc).isoformat(),
                elapsed=elapsed, adapter_files_sha256=files, dataset_sha256=digest(data), dataset_rows=data_receipt["rows"],
                recipe_sha256=digest(recipe), optimizer_witness_sha256=digest(witness_path), last_training_loss=losses[-1]["loss"],
                current_adapter_path=str(target), resume_checkpoint=str(checkpoint), reload_verified=False, **lineage)
    if target.exists():
        kept = read(target / "model-card.json")
        if (kept["adapter_files_sha256"] != files or kept["dataset_sha256"] != card["dataset_sha256"]
                or kept["recipe_sha256"] != card["recipe_sha256"]
                or kept.get("init_adapter_source") != card.get("init_adapter_source")
                or any(digest(target / n) != h for n, h in files.items())):
            raise ArchiveError("Existing archive has different provenance or bytes")
        return kept
    with TemporaryDirectory(prefix=".adapter-", dir=storage) as work:
        staging = Path(work) / "release"
        staging.mkdir()
        for name, expected in files.items():
            copyfile(checkpoint / name, staging / name)
            if digest(staging / name) != expected:
                raise ArchiveError("Adapter changed while copying")
        (staging / "model-card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        staging.rename(target)
    return card


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("archive")
    p.add_argument("spec", type=Path)
    a = p.parse_args()
    project = a.project.resolve(strict=True)
    storage = under(project, a.archive)
    filesystem = subprocess.check_output(["findmnt", "-T", str(project), "-n", "-o", "FSTYPE"], text=True, timeout=12).strip()
    if filesystem not in {"afs", "openafs", "nfs", "nfs4"}:
        raise ArchiveError("Project does not resolve to shared AFS/NFS")
    storage.mkdir(exist_ok=True, parents=True)
    models = read(a.spec)["models"]
    handles = [m["slurm_step"] for m in models]
    if not handles or len(set(handles)) != len(handles) or not all(re.fullmatch(r"[0-9]+\.[0-9]+", h) for h in handles):
        raise ArchiveError("Expected unique exact numbered Slurm steps")
    ledger = subprocess.check_output(["sacct", "-nP", "-j", ",".join(handles), "-o",
                                      "JobIDRaw,State,ExitCode,Elapsed"], text=True, timeout=18)
    rows = [line.split("|") for line in ledger.splitlines() if line]
    result = []
    for config in models:
        handle = config["slurm_step"]
        try:
            result.append(archive(project, storage, config, [row[1:4] for row in rows if row[0] == handle]))
        except (ArchiveError, OSError, KeyError, TypeError, ValueError) as error:
            result.append(dict(slurm_step=handle, state="ARCHIVE_ERROR", reason=type(error).__name__))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
