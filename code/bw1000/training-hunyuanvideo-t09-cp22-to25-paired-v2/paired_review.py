"""Review the fixed six-update CP25 denominator, including partial native journals."""
from pathlib import Path
import math

from contract import REQUEST, load, need, read
from promotion import ARM_PINS, PLANNED, STEPS, journal_record, join


def native(root):
    root = Path(root) / "step25-paired"
    outcome = dict(planned_updates=PLANNED, completed_updates=0, missing_updates=PLANNED,
                   update_completion_uncertain=False, native_evidence_complete=False, arms={},
                   performance_qualified=False, recovery_qualified=False)
    records = {}
    for arm in ARM_PINS:
        folder = root / arm
        arm_result = outcome["arms"][arm] = dict(planned=len(STEPS), completed=0, steps={})
        rows = []
        for step in STEPS:
            journal = folder / f"step-{step}"
            row = arm_result["steps"][str(step)] = dict(attempted=False, uncertain=False, completed=False)
            try:
                expected = journal_record(arm, step)
                intent, returned = journal / "optimizer-intent.json", journal / "optimizer-returned.json"
                if intent.exists():
                    value, row["intent"] = load(intent, 4096)
                    need(value == expected, "EXACT_NATIVE_MUON_PER_STEP_INTENT")
                    row.update(attempted=True, uncertain=True)
                if returned.exists():
                    value, row["returned"] = load(returned, 4096)
                    need(row["attempted"] and value == expected, "EXACT_NATIVE_MUON_RETURN_AFTER_INTENT")
                    row.update(completed=True, uncertain=False)
                    arm_result["completed"] += 1
                result, pin = load(journal / "result.json", 16384)
                need(row["completed"] and result["global_step"] == step
                     and result["coordinate"] == expected["coordinate"] and result["applied_lr"] == expected["applied_lr"]
                     and math.isfinite(result["loss"]) and math.isfinite(result["grad_norm"]) and result["grad_norm"] > 0
                     and result["delta"]["changed_elements"] > 0 and math.isfinite(result["delta"]["L2"])
                     and result["delta"]["L2"] > 0, "EXACT_FINITE_VALID_NATIVE_MUON_STEP")
                row["result"] = pin
                rows.append(result)
            except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
                row["observation_failure"] = type(error).__name__
        try:
            result, pin = load(folder / "result.json", 32768)
            need(result["arm"] == arm and result["steps"] == rows and len(rows) == len(STEPS)
                 and result["input_checkpoint_SHA256"] == ARM_PINS[arm][1], "EXACT_COMPLETE_ARM")
            _, artifact = read(folder / "checkpoint-25/state.pt", 32 << 20)
            need((artifact["bytes"], artifact["SHA256"]) ==
                 (result["checkpoint_bytes"], result["checkpoint_SHA256"]), "EXACT_OUTPUT_CP25_BYTES")
            arm_result.update(result_pin=pin, checkpoint=artifact)
            records[arm] = result
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
            arm_result["observation_failure"] = type(error).__name__
    outcome["completed_updates"] = sum(row["completed"] for row in outcome["arms"].values())
    outcome["missing_updates"] = PLANNED - outcome["completed_updates"]
    outcome["update_completion_uncertain"] = any(
        step["uncertain"] for arm in outcome["arms"].values() for step in arm["steps"].values())
    try:
        summary, pin = load(root / "summary.json", 64 << 10)
        need(set(records) == set(ARM_PINS) and summary["arms"] == records and summary["valid_arms"] == 2
             and summary["planned_updates"] == PLANNED and summary["steps"] == list(STEPS)
             and summary["nominal_steps"] == 25 and summary["implementation"]["request"] == REQUEST
             and summary["domain_effect_verified"] is False
             and join(records) is summary["ending_adapters_differ"], "EXACT_COMPLETE_PAIRED_CP25")
        outcome.update(native_evidence_complete=True, summary_pin=pin,
                       actual_GPU_step=summary["implementation"]["actual_gpu_step"],
                       ending_adapters_differ=summary["ending_adapters_differ"])
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        outcome["summary_failure"] = type(error).__name__
    return outcome
