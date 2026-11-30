"""Read bounded native update journals and CP21 receipts without starting a device."""
from pathlib import Path
import math

from contract import REQUEST,RUN,load,need,read


ARMS=("native_rate","half_rate")


def native(root):
    root=Path(root)/"step21-paired"
    outcome=dict(planned_updates=2,completed_updates=0,missing_updates=2,
                 update_completion_uncertain=False,native_evidence_complete=False,arms={},
                 performance_qualified=False,recovery_qualified=False)
    records={}
    for arm in ARMS:
        attack=root/arm
        row=outcome["arms"][arm]=dict(planned=1,completed=0,attempted=False,uncertain=False)
        try:
            begin=attack/"optimizer-intent.json"
            end=attack/"optimizer-returned.json"
            if begin.exists():
                intent,row["intent"]=load(begin,4096)
                need(intent["global_step"]==21 and intent["arm"]==arm,"EXACT_REAL_MUON_ARM_INTENT")
                row.update(attempted=True,uncertain=True)
            if end.exists():
                returned,row["returned"]=load(end,4096)
                need(row["attempted"] and returned==intent,"EXACT_NATIVE_MUON_RETURN_AFTER_INTENT")
                row.update(completed=1,uncertain=False)
            result,pin=load(attack/"result.json",16384)
            need(row["completed"]==1 and result["global_step"]==21 and len(result["applied_lr"])>0
                 and all(math.isfinite(rate) and rate>0 for rate in result["applied_lr"]),
                 "EXACT_ONE_NATIVE_ARM_UPDATE_AND_POSITIVE_RATE")
            _,cp=read(attack/"checkpoint-21/state.pt",32<<20)
            need(cp["bytes"]==result["checkpoint_bytes"] and cp["SHA256"]==result["checkpoint_SHA256"],
                 "EXACT_INDEPENDENT_STORED_CP21_BYTES")
            row.update(result_pin=pin,checkpoint=cp)
            records[arm]=result
        except (OSError,ValueError,KeyError,TypeError,ArithmeticError) as error:
            row.update(observation_failure=type(error).__name__)
    outcome["completed_updates"]=sum(row["completed"] for row in outcome["arms"].values())
    outcome["missing_updates"]=2-outcome["completed_updates"]
    outcome["update_completion_uncertain"]=any(row["uncertain"] for row in outcome["arms"].values())
    try:
        summary,pin=load(root/"summary.json",32768)
        need(list(records)==list(ARMS) and summary["arms"]==records and summary["attempted_arms"]==list(ARMS)
             and summary["valid_arms"]==2 and summary["nominal_training_steps"]==25 and
             summary["diagnostic_source"]["request"]==REQUEST and
             summary["archive_scalar_match"] is True,"EXACT_COMPLETE_SAME_PROCESS_TWO_ARM_SUMMARY")
        from pair import join
        join(records["native_rate"],records["half_rate"],
             {key:records["native_rate"][key] for key in ("loss","grad_norm")})
        outcome.update(native_evidence_complete=True,summary_pin=pin,
                       actual_GPU_step=summary["diagnostic_source"]["actual_gpu_step"])
    except (OSError,ValueError,KeyError,TypeError,ArithmeticError) as error:
        outcome["summary_failure"]=type(error).__name__
    return outcome
