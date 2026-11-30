"""Independent projection of the two native HY Motion trajectories."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re


SAMPLE = "accad-female1-b10-128"
CACHE = "bf1e602e709febf7e166f7052170144d7f96f4701dcbf7c76cab5f02f41d51cd"
ORIGINAL_BACKEND = "99915023036852297754fe479fbd9374de26e6750398eec20327e815ee1f3112"
HEX = re.compile("[0-9a-f]{64}")
TOLERANCE = 1e-6
ARTIFACTS = {
    "continuous": {"checkpoint-1/state.pt", "checkpoint-2/state.pt", "steps.ndjson", "adapter-final.safetensors"},
    "resume": {"checkpoint-2/state.pt", "steps.ndjson", "adapter-final.safetensors"},
}


def need(ok, code):
    if not ok:
        raise ValueError(code)


def digest(path):
    need(path == path.resolve(strict=True) and path.is_file(), "EXACT_CANONICAL_OWNED_ARTIFACT")
    value = sha256()
    with path.open("rb") as stream:
        pre = path.stat()
        need(0 < pre.st_size <= 512 << 20, "EXACT_BOUNDED_OWNED_ARTIFACT")
        for raw in iter(lambda: stream.read(1 << 20), b""):
            value.update(raw)
        post = path.stat()
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    need(all(getattr(pre, key) == getattr(post, key) for key in fields), "STABLE_OWNED_ARTIFACT")
    return value.hexdigest()


def journal(folder, arm, *, partial=False):
    path = folder / "steps.ndjson"
    expected = [1, 2] if arm == "continuous" else [2]
    if partial and not path.exists():
        return []
    digest(path)
    need(path.stat().st_size <= 32768, "BOUNDED_STEP_JOURNAL")
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    steps = [item["global_step"] for item in records]
    need(steps == expected[:len(steps)] and (partial or steps == expected), "EXACT_ARM_UPDATE_DENOMINATOR")
    for item in records:
        step = item["global_step"]
        need(item["sample_id"] == SAMPLE and item["epoch"] == step - 1 and item["cursor"] == 0
             and item["applied_lr"] == 1e-4 and item["AdamW_optimizer_step_returned"] is True
             and math.isfinite(item["loss"]) and 0 < item["grad_norm"] < math.inf
             and all(HEX.fullmatch(item[field]) for field in ("operand_SHA256", "adapter_before", "adapter_after"))
             and item["adapter_before"] != item["adapter_after"], "EXACT_POSITIVE_FINITE_NATIVE_UPDATE")
    return records


def arm(root, name, step):
    folder = root / name
    receipt = folder / "arm.json"
    digest(receipt)
    need(receipt.stat().st_size <= 32 << 10, "BOUNDED_ARM_RESULT")
    result = json.loads(receipt.read_bytes())
    records = journal(folder, name)
    need(result["arm"] == name and result["step"] == step and result["planned_updates"] == len(records)
         and result["actual_updates"] == len(records) and result["source_base_SHA256"] == ORIGINAL_BACKEND
         and result["training_manifest_SHA256"] == CACHE and result["frames"] == 128 and result["feature_dim"] == 201
         and type(result["pid"]) is int and result["pid"] > 0 and result["records"] == records
         and set(result["files"]) == ARTIFACTS[name], "EXACT_ARM_SCOPE")
    need(all(digest(folder / key) == pin for key, pin in result["files"].items()), "EXACT_NATIVE_ARTIFACT_READBACK")
    for previous, following in zip(records, records[1:]):
        need(previous["adapter_after"] == following["adapter_before"], "CONTINUOUS_ADAPTER_CHAIN")
    expected = {"1", "2"} if name == "continuous" else {"2"}
    need(set(result["checkpoints"]) == expected, "EXACT_ARM_CP_STEPS")
    for number, state in result["checkpoints"].items():
        step_number = int(number)
        need(state["global_step"] == step_number and state["next_global_step"] == step_number + 1
             and state["next_data_epoch"] == step_number and state["next_data_cursor"] == 0
             and all(HEX.fullmatch(state[key]) for key in
                     ("adapter_SHA256", "optimizer_SHA256", "RNG_SHA256", "contract_SHA256", "integrity_SHA256")),
             "EXACT_CHECKPOINT_BOUNDARY_PROJECTION")
    return result


def compare(root: Path, step: str):
    a, b = (arm(root, name, step) for name in ("continuous", "resume"))
    cp1 = a["checkpoints"]["1"]
    need(a["pid"] != b["pid"] and a["effective_backend_SHA256"] == b["effective_backend_SHA256"]
         and HEX.fullmatch(a["effective_backend_SHA256"])
         and a["initial_adapter_SHA256"] == a["records"][0]["adapter_before"] and a["restored"] is None
         and b["restored"] == dict(cp1, checkpoint_SHA256=a["files"]["checkpoint-1/state.pt"],
                                  native_restored_state_and_RNG_exact=True)
         and cp1["contract_SHA256"] == a["checkpoints"]["2"]["contract_SHA256"] == b["checkpoints"]["2"]["contract_SHA256"]
         and b["initial_adapter_SHA256"] == b["records"][0]["adapter_before"] == a["records"][0]["adapter_after"],
         "EXACT_NEW_PROCESS_FROM_ONLY_CONTINUOUS_CP1")
    left, right = a["records"][1], b["records"][0]
    abs_errors = {key: abs(left[key] - right[key]) for key in ("loss", "grad_norm")}
    equal = {key: left[key] == right[key] for key in ("operand_SHA256", "adapter_before", "adapter_after")}
    equal["full_CP2_state"] = a["checkpoints"]["2"] == b["checkpoints"]["2"]
    return dict(case="native_flow_matching_b10_cp1_to2", step=step, planned_updates=3, actual_updates=3,
                continuous_updates=2, resumed_updates=1, source_checkpoint_step=1, final_step=2,
                step2_error=abs_errors, step2_equal=equal, tolerance=TOLERANCE,
                CP2_wire_equal=a["files"]["checkpoint-2/state.pt"] == b["files"]["checkpoint-2/state.pt"],
                recovered_exactly=all(equal.values()) and all(x <= TOLERANCE for x in abs_errors.values()),
                training_sample=SAMPLE, development_B11_consumed=False, formal_domain_credit=0)
