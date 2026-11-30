"""Read actual per-arm Muon journals and CP22 artifacts without importing Torch."""
from pathlib import Path
import math

from contract import REQUEST, load, need, read
from promotion import ARM_PINS, LR, join


def native(root):
    root = Path(root) / "step22-paired"
    outcome = dict(planned_updates=2, completed_updates=0, missing_updates=2,
                   update_completion_uncertain=False, native_evidence_complete=False, arms={},
                   performance_qualified=False, recovery_qualified=False)
    records = {}
    for arm in ARM_PINS:
        folder = root / arm
        row = outcome["arms"][arm] = dict(planned=1, completed=0, attempted=False, uncertain=False)
        try:
            intent = folder / "optimizer-intent.json"
            returned = folder / "optimizer-returned.json"
            expected = dict(global_step=22, arm=arm, factor=1., applied_lr=[LR])
            if intent.exists():
                value, row["intent"] = load(intent, 4096)
                need(value == expected, "EXACT_STEP22_NATIVE_MUON_INTENT")
                row.update(attempted=True, uncertain=True)
            if returned.exists():
                value, row["returned"] = load(returned, 4096)
                need(row["attempted"] and value == expected, "EXACT_STEP22_NATIVE_MUON_RETURN_AFTER_INTENT")
                row.update(completed=1, uncertain=False)
            result, pin = load(folder / "result.json", 16384)
            need(row["completed"] == 1 and result["global_step"] == 22 and result["arm"] == arm
                 and result["factor"] == 1. and result["applied_lr"] == [LR]
                 and result["input_checkpoint_SHA256"] == ARM_PINS[arm][1]
                 and math.isfinite(result["loss"]) and math.isfinite(result["grad_norm"]) and result["grad_norm"] > 0
                 and result["delta"]["changed_elements"] > 0 and math.isfinite(result["delta"]["L2"])
                 and result["delta"]["L2"] > 0, "EXACT_ONE_VALID_CP22_NATIVE_UPDATE_FROM_EACH_CP21")
            _, cp = read(folder / "checkpoint-22/state.pt", 32 << 20)
            need((cp["bytes"], cp["SHA256"]) == (result["checkpoint_bytes"], result["checkpoint_SHA256"]),
                 "EXACT_INDEPENDENT_NATIVE_CP22_BYTES")
            row.update(result_pin=pin, checkpoint=cp)
            records[arm] = result
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
            row.update(observation_failure=type(error).__name__)
    outcome["completed_updates"] = sum(row["completed"] for row in outcome["arms"].values())
    outcome["missing_updates"] = 2 - outcome["completed_updates"]
    outcome["update_completion_uncertain"] = any(row["uncertain"] for row in outcome["arms"].values())
    try:
        summary, pin = load(root / "summary.json", 32768)
        need(list(records) == list(ARM_PINS) and summary["arms"] == records
             and summary["valid_arms"] == summary["planned_arms"] == summary["planned_updates"] == 2
             and summary["nominal_steps"] == 25 and summary["step"] == 22
             and summary["implementation"]["request"] == REQUEST and summary["domain_effect_verified"] is False
             and join(records) is summary["ending_adapters_differ"],
             "EXACT_COMPLETE_CP22_PAIRED_JOURNALS_AND_SHARED_INPUTS")
        outcome.update(native_evidence_complete=True, summary_pin=pin,
                       actual_GPU_step=summary["implementation"]["actual_gpu_step"],
                       ending_adapters_differ=summary["ending_adapters_differ"])
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        outcome["summary_failure"] = type(error).__name__
    return outcome
