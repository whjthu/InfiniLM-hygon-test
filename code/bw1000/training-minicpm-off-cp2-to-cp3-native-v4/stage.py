"""Once-only source/asset materialization on the login host. No scheduler call."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import signal

import contract
from cp3_run import compare_model_identity, plan_from_original, verify_checkpoint
import order
from render import render

HERE = Path(__file__).resolve().parent
CORE_SHA = "dcf5356c2879bb2c61b1de1f0f037d8fd312542775e46e6556c6f6d89dc0ee82"


def put(path, value):
    raw = value if isinstance(value, bytes) else order.wire(value)
    with path.open("xb") as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    return dict(path=str(path), bytes=len(raw), SHA256=sha256(raw).hexdigest())


def plain(pin):
    return {key: pin[key] for key in ("bytes", "SHA256")}


def pack(pin):
    mf = json.loads(order.read(HERE / "BUNDLE.json", pin, 16384))
    required = {"stage.py", "contract.py", "cp3_run.py", "cp3_callback.py", "reload_cp3.py", "render.py",
                "order.py", "render_worker.py", "render_owner.py", "scope_contract.py", "base-owner.py",
                "base-worker.py", "snapshot.py", "owned_processes.py", "read_training_slurm_membership.py",
                "slurm_accounting.py", "prepare_minicpm_usgs_pair_target_v3.py"}
    contract.need(set(mf) == required, "CP3_EXACT_FULL_STAGE_SOURCE_CLOSURE")
    return {name: order.read(HERE / name, wanted["SHA256"], 512 << 10, exact=wanted["bytes"])
            for name, wanted in mf.items()}


def stage(scope_path, publication, manifest):
    raw = scope_path.read_bytes()
    scope = contract.scopes(json.loads(raw))
    contract.need(re.fullmatch("[0-9a-f]{40}", publication) and scope["publication"] == publication
                  and scope["source_manifest_SHA256"] == manifest and scope["stage_GO"] is True
                  and scope["GPU_GO"] is scope["training_GO"] is False, "CP3_SOURCE_STAGE_ONLY")
    members = pack(manifest)
    target = order.R / "results" / scope["label"]
    contract.need(not os.path.lexists(target), "CP3_NEW_EXCLUSIVE_WORK_ROOT")
    original, slots = contract.handoff()
    plan = plan_from_original(original, target, scope["port"])
    cp = verify_checkpoint()
    old_ready = json.loads(order.read(order.RUN / "asset-stage-complete.json", order.STAGE_PIN))
    old = json.loads(order.read(order.RUN / "asset-stage-record.json", old_ready["stage"]["SHA256"],
                                 exact=old_ready["stage"]["bytes"]))
    compare_model_identity(old["model_files"])
    framework = old["framework"]
    frame_pin = framework["manifest"]
    contract.need(framework["files"] == 393 and frame_pin["path"] == str(order.RUN / "framework-installed-files.json"),
                  "CP3_FROZEN_393_FRAMEWORK_AND_TWO_RECOVERY_PATCHES")
    frame_data = order.read(Path(frame_pin["path"]), frame_pin["SHA256"], 2 << 20, exact=frame_pin["bytes"])
    files = json.loads(frame_data)
    contract.need(len(files) == 393 and set(framework["patched"]) ==
                  {"vlm/runtime/resume_cursor.py", "vlm/runtime/resume_witness.py"}, "CP3_ORIGINAL_FRAMEWORK_SET")
    core = order.read(order.RUN / "src/SOURCE_FILES.json", CORE_SHA)
    core_files = json.loads(core)["files"]
    assets = old["model_files"]

    target.mkdir(mode=0o700)
    scratch = target / "native-scratch"
    scratch.mkdir(mode=0o700)
    for directory in ("tmp", "var-tmp"):
        (scratch / directory).mkdir(mode=0o700)
    put(target / "off-scope.json", raw)
    src = target / "src"
    src.mkdir(mode=0o700)
    source = {}
    source["src/SOURCE_FILES.json"] = plain(put(src / "SOURCE_FILES.json", core))
    for name, pin in core_files.items():
        contract.need(Path(name).name == name, "CP3_EXACT_ORIGINAL_CORE_MEMBER")
        body = order.read(order.RUN / "src" / name, pin["SHA256"], 2 << 20, exact=pin["bytes"])
        source["src/" + name] = plain(put(src / name, body))
    for name in ("contract.py", "cp3_run.py", "cp3_callback.py", "reload_cp3.py", "order.py"):
        source["src/" + name] = plain(put(src / name, members[name]))
    deps = src / "owner-deps"
    deps.mkdir(mode=0o700)
    for name in ("read_training_slurm_membership.py", "slurm_accounting.py", "prepare_minicpm_usgs_pair_target_v3.py"):
        put(deps / name, members[name])
    for name, pin in files.items():
        path = PurePosixPath(name)
        contract.need(not path.is_absolute() and ".." not in path.parts and path.as_posix() == name,
                      "CP3_EXACT_SAFE_FRAMEWORK_MEMBER")
        body = order.read(order.RUN / "framework" / Path(name), pin["SHA256"], 2 << 20, exact=pin["bytes"])
        destination = target / "framework" / Path(name)
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        source["framework/" + name] = plain(put(destination, body))
    slots_pin = put(target / "expected-slots.private.json", {"request": scope["request"], "ranks": slots})
    binding = put(target / "resume-binding.json", dict(request=scope["request"], checkpoint=str(order.CP2),
                  checkpoint_files=cp, slots=slots_pin["path"], slots_SHA256=slots_pin["SHA256"]))
    plan_pin = put(target / "resumed-plan.json", plan)
    stage_pin = put(target / "asset-stage-record.json", dict(state="OFF_CP2_TO_CP3_STAGED", request=scope["request"],
        parent=scope["parent"], node=scope["node"], port=scope["port"], scope_SHA256=sha256(raw).hexdigest(),
        source_manifest_SHA256=manifest, source_rows=6, train_media=4, original_5356=contract.ORDER_SHA,
        original_5471=contract.SOURCE_SHA, actual_optimizer_updates=0, actual_GPU_steps=0,
        source_members=source, slots=slots_pin, resume=binding, plan=plan_pin, model_files=assets))
    worker, owner = render(scope, stage_pin["SHA256"], members["base-worker.py"], members["base-owner.py"])
    directory = target / "target-worker"
    directory.mkdir(mode=0o700)
    workers = {name: put(directory/name, body) for name, body in
               {"worker.py": worker, **{k: members[k] for k in ("snapshot.py", "owned_processes.py")}}.items()}
    host = put(target / "owner.py", owner)
    ready = put(target / "asset-stage-complete.json", dict(request=scope["request"], stage=stage_pin, target=workers,
                   owner=host, scope_SHA256=sha256(raw).hexdigest()))
    return dict(request=scope["request"], scope_SHA256=sha256(raw).hexdigest(), asset_stage_complete_SHA256=ready["SHA256"],
                actual_GPU=0, planned_native_forwards=32, planned_updates=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", type=Path, required=True)
    p.add_argument("--publication", required=True)
    p.add_argument("--manifest", required=True)
    a = p.parse_args()
    def timeout(*_):
        raise TimeoutError("CP3_EXACT_STAGE_DEADLINE")
    os.umask(0o077)
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(240)
    try:
        print(json.dumps(stage(a.scope, a.publication, a.manifest), sort_keys=True))
    finally:
        signal.alarm(0)
