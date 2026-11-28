"""Derive the actual one-arm CP3 owner and worker from the qualified OFF2 entry."""
import re

import contract
from render_worker import change, render_worker
from render_owner import render_owner


def previous_scope(scope):
    ack = dict(contract.scopes(scope))
    ack["label"] = "training-minicpm-off-native2-" + ack["request"][:12]
    return ack


def render(scope, stage_sha, worker_bytes, owner_bytes):
    legacy = previous_scope(scope)
    worker = render_worker(worker_bytes, legacy, stage_sha).decode()
    owner = render_owner(owner_bytes, legacy, stage_sha).decode()
    for item in ("worker", "owner"):
        source = worker if item == "worker" else owner
        source = change(source, repr(legacy["label"]), repr(scope["label"]))
        if item == "worker":
            worker = source
        else:
            owner = source

    a = worker.index("def source_and_data(config):")
    b = worker.index("def checkpoint_inventory(", a)
    worker = worker[:a] + '''def source_and_data(config):
    sys.path.insert(0, str(RUN / "src"))
    from cp3_run import source_and_data as verified
    return {"resumed": verified(RUN, config, file_pin, read, checked_record)}


''' + worker[b:]
    worker = worker.replace("'continuous'", "'resumed'")
    worker = change(worker, "    if arm=='resumed':\n        saved=read(run/'continuous-checkpoint-20-files.json')", '''    if arm=='resumed':
        from cp3_run import resume_config
        witness.update(resume_config(run))
    if arm=='unreachable_predecessor':
        saved=read(run/'continuous-checkpoint-20-files.json')''')
    a = worker.index("    if arm=='unreachable_predecessor':")
    b = worker.index("    cfg=run/", a)
    worker = worker[:a] + worker[b:]
    worker = change(worker, "expected=8", "expected=4")
    worker = change(worker, "steps==[1,2]", "steps==[3]")
    worker = change(worker, "value['completed_global_step']==2", "value['completed_global_step']==3")
    worker = change(worker, "value['saved_checkpoints']==[2]", "value['saved_checkpoints']==[3]")
    worker = change(worker, "checkpoint_inventory(RUN,arm,2,budget)", "checkpoint_inventory(RUN,arm,3,budget)")
    worker = worker.replace("planned_updates=2", "planned_updates=1").replace("planned_micro_per_rank=8", "planned_micro_per_rank=4")
    worker = change(worker, "planned_total_optimizer_updates=2,planned_native_forwards=64",
                    "planned_total_optimizer_updates=1,planned_native_forwards=32")
    worker = change(worker, "        device=load_module(", '''        step = os.environ["SLURM_STEP_ID"]
        cgroup = f"/job_{PARENT}/step_{step}/"
        need(any(cgroup in row + "/" for row in Path("/proc/self/cgroup").read_text().splitlines()),
             "CP3_ACTUAL_NUMERIC_GPU_CGROUP")
        device=load_module(''')
    a = worker.index("        from scope_contract import audit_ranks\n")
    b = worker.index("        outcome['passed']=True", a)
    worker = worker[:a] + '''        from cp3_run import audit_run
        save(RUN / "off-cp3.json", audit_run(RUN, REQUEST, read, file_pin))
''' + worker[b:]

    owner = change(owner, "'exec', '--rocm', '--no-home'",
                   "'exec', '--contain', '--rocm', '--no-home'")
    owner = owner.replace("('continuous',)", "('resumed',)")
    owner = change(owner, "planned_native_forwards=64, planned_updates=2", "planned_native_forwards=32, planned_updates=1")
    owner = change(owner, "off-first-two.json", "off-cp3.json")
    owner = change(owner, "recovery['native_forwards']==64 and recovery['actual_optimizer_updates']==2",
                   "recovery['native_forwards']==32 and recovery['actual_optimizer_updates']==1")
    owner = change(owner, "    binds = ((RUN, RUN, 'rw'),", f"""    binds = ((RUN/'native-scratch/tmp', '/tmp', 'rw'), (RUN/'native-scratch/var-tmp', '/var/tmp', 'rw'),
             (RUN, RUN, 'rw'), (RUN/'framework', None, 'ro'), (RUN/'src', None, 'ro'),
             (Path({contract.order.RUN.as_posix()!r}), None, 'ro'),
             (Path({contract.order.CPU6.as_posix()!r}), None, 'ro'),
             (Path({contract.ORDER.as_posix()!r}), None, 'ro'), (Path({contract.SOURCE_ROW.as_posix()!r}), None, 'ro'),""")
    owner = change(owner, "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1; ",
                   "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TMPDIR=/tmp TMP=/tmp TEMP=/tmp; "
                   "export HF_HOME=/tmp/cp3-cache/hf HF_DATASETS_CACHE=/tmp/cp3-cache/datasets "
                   "HF_HUB_CACHE=/tmp/cp3-cache/hub HF_MODULES_CACHE=/tmp/cp3-cache/modules "
                   "XDG_CACHE_HOME=/tmp/cp3-cache/xdg MODELSCOPE_CACHE=/tmp/cp3-cache/modelscope "
                   "HF_DATASETS_OFFLINE=1; ")
    owner = change(owner, "    pythonpath = '/vision:", "    pythonpath = str(RUN/'src') + ':/vision:")
    owner = change(owner, " + ':' + str(RUN / 'src')", "")
    owner = change(owner, "and stage['state']=='OFF_SIX_TO_800_STAGED'", "and stage['state']=='OFF_CP2_TO_CP3_STAGED'")
    for name, text in (("owner.py", owner), ("worker.py", worker)):
        compile(text, name, "exec")
    return worker.encode(), owner.encode()
