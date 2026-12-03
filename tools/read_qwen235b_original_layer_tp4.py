"""Independently read the bounded original Qwen layer attempt after native terminal accounting."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

from launch_glm53_dsa_hip_backward import slurm


LABEL = "qwen235b-original-layer2-bf16-local-tp4ep4sp-v1"
RANK_BYTES = 1244676608
MIN_FREE = 16 << 30
PHASES = ("start", "collectives", "constructed", "loaded", "update")
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE"}


def artifact_sha(path):
    if not path.is_file():
        return None
    digest = sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            digest.update(data)
    return digest.hexdigest()


def collect(output, step):
    if output.name != LABEL or not re.fullmatch(r"1194900\.\d+", step):
        raise ValueError("Use the original component directory and exact native step")
    columns = "JobIDRaw,JobName%128,State,ExitCode,ElapsedRaw,AllocTRES%96,NodeList,MaxRSS"
    rows = slurm("sacct", "-j", step, "--duplicates", "-n", "-P", "-o", columns)
    row, = [item.split("|") for item in rows if item.startswith(step + "|")]
    native_state = row[2].split()[0].removesuffix("+")
    if row[1] != LABEL or native_state not in TERMINAL:
        raise ValueError("The exact component has not reached a recognized native terminal")
    phase_count = {name: 0 for name in PHASES}
    rank_proofs = []
    missing = []
    invalid = []
    card_identities = set()
    for rank in range(4):
        docs, pins = {}, {}
        for phase in PHASES:
            path = output / "ranks" / f"rank-{rank:02d}-{phase}.json"
            if not path.is_file():
                missing.append([rank, phase])
                continue
            raw = path.read_bytes()
            if len(raw) > 1 << 20:
                raise ValueError("Unexpected rank evidence extent")
            data = json.loads(raw)
            if data["rank"] != rank or not isfinite(data["wall_seconds"]):
                invalid.append([rank, phase])
                continue
            if data.get("memory", {}).get("free", 0) < MIN_FREE:
                invalid.append([rank, f"{phase}_memory"])
            docs[phase] = data
            pins[phase] = sha256(raw).hexdigest()
            phase_count[phase] += 1
        if "collectives" in docs:
            topology = docs["collectives"]["native"]
            card_identities.add((topology["host"], topology["device"]))
            if (topology["rank"] != rank or topology["world"] != 4 or topology["pipeline_spans_hosts"]
                    or topology["backend"] != "nccl" or sorted(topology["groups"]["tensor"]) != list(range(4))
                    or sorted(topology["groups"]["expert"]) != list(range(4)) or topology["groups"]["pipeline"] != [rank]):
                invalid.append([rank, "native_collectives"])
        if "loaded" in docs:
            data = docs["loaded"]
            if data["copied_tensor_bytes"] != RANK_BYTES or data["rank_tensor_copies"] != 105:
                invalid.append([rank, "loaded_original_extent"])
        if "update" in docs:
            data = docs["update"]
            if (not isfinite(data["loss"]) or not data["zero_adapter_identity"] or data["original_weight_gradients"]
                    or data["local_adapter_updates"] != 1 or data["whole_model_optimizer_updates"] != 0
                    or data["controlled_sequence_length"] != 512 or data["original_layer_zero_based"] != 2
                    or data["routing"][0] != data["routing"][1] or data["routing"][0]["tokens"] != 128):
                invalid.append([rank, "adapter_update"])
        rank_proofs.append({"rank": rank, "phases": pins})
    complete = (native_state == "COMPLETED" and row[3] == "0:0" and "gres/dcu=4" in row[5].split(",")
                and not missing and not invalid and len(card_identities) == 4
                and len({host for host, _ in card_identities}) == 1)
    return {"step": step, "terminal_state": native_state, "accounting": dict(zip(columns.split(","), row, strict=True)),
            "phase_counts": phase_count, "missing_phases": missing, "invalid_phases": invalid, "rank_receipts": rank_proofs,
            "actual_confirmed_weight_bytes": phase_count["loaded"] * RANK_BYTES, "component_pass": complete,
            "full_model_optimizer_updates": 0, "stdout_sha256": artifact_sha(output / "stdout"),
            "stderr_sha256": artifact_sha(output / "stderr"), "intent_sha256": artifact_sha(output / "intent.json")}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--step", required=True)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()
    result = collect(args.output, args.step)
    with args.receipt.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True)
    print(json.dumps(result, sort_keys=True))
