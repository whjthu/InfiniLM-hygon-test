"""Read the completed four-DCU same-grad Qwen layer attribution from original native artifacts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

import read_qwen235b_original_layer_tp4 as common

LABEL = "qwen235b-original-layer2-bf16-local-tp4ep4sp-same-grad-v2"
STAGE = "forward-attribution"
ORDER = ("rmsnorm", "qkv", "attention_projection", "attention", "router_probabilities",
         "routing_map", "moe", "output")
MODES = {"control": True, "repeat": True, "no_grad": False, "zero_lora": True}
SAMPLE_BYTES = 1 << 20


def digest_field(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def read_rank(path, rank):
    with path.open("rb") as stream:
        raw = stream.read(SAMPLE_BYTES + 1)
    if len(raw) > SAMPLE_BYTES:
        raise ValueError("Attribution rank record exceeds its bounded JSON extent")
    r = json.loads(raw)
    if r["rank"] != rank or not isfinite(r["wall_seconds"]) or r["wall_seconds"] <= 0:
        raise ValueError("Invalid attribution rank or timer")
    if set(r["modes"]) != set(MODES):
        raise ValueError("Missing exact mode controls")
    baseline_rng = r["modes"]["control"]["rng_before"]
    for name, actual in r["modes"].items():
        if actual["grad_enabled"] is not MODES[name] or actual["rng_before"] != baseline_rng:
            raise ValueError("The exact grad mode or restored initial RNG hash differs")
        if actual["rng_changed"] is not (actual["rng_before"] != actual["rng_after"]):
            raise ValueError("RNG change counter contradicts the before and after hashes")
    if any(r["ordinary_dropout"].values()):
        raise ValueError("The exact model/dropout contrast differs")
    stable_rng = all(row["rng_changed"] is False for row in r["modes"].values())
    if r["rng_stable"] is not stable_rng:
        raise ValueError("Inconsistent zero-dropout/RNG verdict")
    if len(r["original_tensors"]) != 71 or any(
            info["dtype"] != "torch.bfloat16" or not digest_field(info["sha256"]) or not info["shape"]
            for info in r["original_tensors"].values()):
        raise ValueError("The precise 71 original local BF16 tensor identities were not provided")

    expected_comparisons = {"unwrapped_grad_repeat", "unwrapped_no_grad", "zero_lora_grad"}
    if set(r["compared"]) != expected_comparisons:
        raise ValueError("Missing an independent native comparison")
    comparisons = {}
    for name, summary in r["compared"].items():
        boundaries = summary["boundaries"]
        if set(boundaries) != set(ORDER):
            raise ValueError("Missing native stage boundary")
        for item in boundaries.values():
            if (item["same_type_and_extent"] is not True or type(item["mismatched_values"]) is not int
                    or not 0 <= item["mismatched_values"] <= item["elements"]
                    or item["exact_values"] is not (item["mismatched_values"] == 0)):
                raise ValueError("Invalid exact native comparison counts")
        first = next((k for k in ORDER if not boundaries[k]["exact_values"]), None)
        if first != summary["first_different_stage"]:
            raise ValueError("First differing stage is inconsistent")
        comparisons[name] = {"first_different_stage": first, "output": boundaries["output"]}
    stable_graph = (comparisons["unwrapped_grad_repeat"]["first_different_stage"] is None
                    and comparisons["zero_lora_grad"]["first_different_stage"] is None)
    if r["same_graph_strict_equality"] is not stable_graph:
        raise ValueError("Inconsistent exact same-graph verdict")
    if set(r["adapter_internals"]) != {"qkv", "attention_projection"} or set(r["qkv_shadow_fp32"]) != {
            "control", "repeat", "no_grad", "zero_lora"}:
        raise ValueError("Missing adapter base/add boundaries or FP32 shadow")
    for name, hashes in r["activation_sha256"].items():
        expected = set(ORDER) | ({"qkv_before_lora", "attention_projection_before_lora"} if name == "zero_lora" else set())
        if set(hashes) != expected or not all(map(digest_field, hashes.values())):
            raise ValueError("Untethered native comparison tensors")
    if set(r["activation_sha256"]) != set(MODES):
        raise ValueError("Native comparison mode digests are incomplete")
    return {"rank": rank, "evidence_sha256": sha256(raw).hexdigest(), "wall_seconds": r["wall_seconds"],
            "accepted": stable_graph and stable_rng, "rng_stable": stable_rng,
            "comparisons": comparisons, "adapter_internals": r["adapter_internals"],
            "qkv_shadow_fp32": r["qkv_shadow_fp32"]}


def collect(output, step):
    # Reuse baseline terminal/tensor/update validation for the new name in this dedicated process.
    common.LABEL = LABEL
    result = common.collect(output, step)
    accepted = []
    result["forward_attribution"] = []
    for rank in range(4):
        path = output / "ranks" / f"rank-{rank:02d}-{STAGE}.json"
        try:
            data = read_rank(path, rank)
        except FileNotFoundError:
            result["missing_phases"].append([rank, STAGE])
            continue
        except (ValueError, KeyError, TypeError) as err:
            result["invalid_phases"].append([rank, STAGE, str(err)])
            continue
        result["forward_attribution"].append(data)
        accepted.append(data["accepted"])
    result["phase_counts"][STAGE] = len(accepted)
    result["component_pass"] = result["component_pass"] and len(accepted) == 4 and all(accepted)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    final = collect(args.output, args.step)
    with args.receipt.open("x", encoding="utf-8") as stream:
        json.dump(final, stream, sort_keys=True)
    print(json.dumps(final, sort_keys=True))
