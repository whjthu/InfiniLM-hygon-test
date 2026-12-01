"""Derive the bounded resume launchers from the actual MiniCPM V4 runtime."""

from render_owner import render_owner
from render_worker import change, render_worker
from resume_binding import SOURCE_RUN
import step4_binding as step4


RUNTIME_MEMBERS = ("resume_binding.py", "resume_callback.py", "resume_runtime.py",
                   "step4_binding.py", "STEP4_RANK_PINS.json")


def worker(original, scope, stage_sha):
    source = render_worker(original, scope, stage_sha).decode()
    members = ",".join(repr(name) for name in RUNTIME_MEMBERS)
    source = change(source, "'private_lock.py')", f"'private_lock.py',{members})")
    source = change(source, "'private_lock.py'},'OFF_OVERLAY_MEMBERS'",
                    f"'private_lock.py',{members}}},'OFF_OVERLAY_MEMBERS'")
    source = change(source, "    return {'continuous':plan}",
                    "    from resume_runtime import source_plan\n"
                    "    return {'resumed':source_plan(RUN,PORT,file_pin)}")
    start = source.index("    if arm=='resumed':\n        saved=read(")
    end = source.index("    cfg=run/", start)
    source = source[:start] + '''    from resume_runtime import witness_binding
    witness.update(witness_binding(plan,CHECKPOINT_NAMES))
''' + source[end:]
    source = change(source, "expected=8", "expected=4")
    source = change(source, "steps==[1,2]", "steps==[4]")
    source = change(source, "value['completed_global_step']==2", "value['completed_global_step']==4 and value['declared_observation_window_complete'] is True")
    source = change(source, "value['saved_checkpoints']==[2] and value['request']==REQUEST",
                    "value['saved_checkpoints']==[4]")
    source = source.replace("planned_updates=2,", "planned_updates=1,").replace("planned_micro_per_rank=8,", "planned_micro_per_rank=4,")
    source = change(source, "planned_total_optimizer_updates=2,planned_native_forwards=64,planned_arms=['continuous']",
                    "planned_total_optimizer_updates=1,planned_native_forwards=32,planned_arms=['resumed']")
    source = change(source, "for arm in ('continuous',):", "for arm in ('resumed',):")
    source = change(source, "checkpoint_inventory(RUN,arm,2,budget)",
                    "checkpoint_inventory(RUN,arm,4,budget)")
    start = source.index("        from scope_contract import audit_ranks\n")
    end = source.index("        outcome['passed']=True", start)
    source = source[:start] + '''        from resume_runtime import outcome as resume_outcome
        save(RUN/'off-cp4-native-after-half-cp3.json',resume_outcome(RUN,REQUEST,read,file_pin))
''' + source[end:]
    compile(source, "resume worker", "exec")
    return source.encode()


def owner(original, scope, stage_sha):
    source = render_owner(original, scope, stage_sha).decode()
    source = change(source, "for arm in ('continuous',)", "for arm in ('resumed',)")
    source = change(source, "(RUN/'framework', None, 'ro'), (RUN/'src', None, 'ro'), (RUN/'view', None, 'ro'),",
                    "(RUN/'framework', None, 'ro'), (RUN/'src', None, 'ro'), (RUN/'view', None, 'ro'),\n"
                    f"             (Path({str(SOURCE_RUN)!r}), None, 'ro'),"
                    f" (Path({step4.CP3_RUN.as_posix()!r}), None, 'ro'),"
                    f" (Path({step4.CONTROL_RUN.as_posix()!r}), None, 'ro'),"
                    f" (Path({step4.CP3_INSPECTION.as_posix()!r}), None, 'ro'),")
    source = change(source, "planned_native_forwards=64, planned_updates=2",
                    "planned_native_forwards=32, planned_updates=1")
    source = change(source, "off-first-two.json", "off-cp4-native-after-half-cp3.json")
    source = change(source, "recovery['same_update_on_all_ranks'] is True and recovery['native_forwards']==64 and recovery['actual_optimizer_updates']==2",
                    "recovery['rank_agreement'] is True and recovery['native_forwards']==32 and recovery['actual_optimizer_updates']==1")
    compile(source, "resume owner", "exec")
    return source.encode()
