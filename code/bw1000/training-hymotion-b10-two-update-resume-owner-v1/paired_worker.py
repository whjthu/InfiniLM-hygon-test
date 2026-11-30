"""Run a bounded native B10 pair in two separate processes on one admitted DCU."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

from pair_contract import ARTIFACTS, CACHE, ORIGINAL_BACKEND, SAMPLE, arm, compare, digest, journal, need


def exclusive(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def instrument(code):
    need(sha256(code).hexdigest() == ORIGINAL_BACKEND, "EXACT_ORIGINAL_SEALED_6219_PROJECTION")
    before = b"            optimizer.step()\n"
    after = b'                "sample_id": sample["sample_id"],\n'
    need(code.count(before) == code.count(after) == 1, "EXACT_NATIVE_ADAMW_AND_RECORD_ANCHORS")
    code = code.replace(before, b"""            pair_lr = float(optimizer.param_groups[0]["lr"])
            if type(optimizer) is not torch.optim.AdamW or len(optimizer.param_groups) != 1 or pair_lr != 1e-4:
                raise ValueError("EXACT_NATIVE_POSITIVE_ADAMW_LR")
            pair_adapter_before = _adapter_sha(transformer)
            pair_operand = hy_resume.tree_sha256({
                "clean": clean, "noise": noise, "timestep": timestep, "noised": noised,
                "target": target, "vtxt": vtxt_input, "ctxt": ctxt_input,
                "x_mask": x_mask, "ctxt_mask": ctxt_mask,
            })
            optimizer.step()
            pair_adapter_after = _adapter_sha(transformer)
""")
    return code.replace(after, after + b"""                "applied_lr": pair_lr,
                "AdamW_optimizer_step_returned": True,
                "operand_SHA256": pair_operand,
                "adapter_before": pair_adapter_before,
                "adapter_after": pair_adapter_after,
""")


def original_worker():
    sys.path.insert(0, "/bundle")
    import worker
    return worker


def checkpoint(backend, payload, step):
    h = backend.hy_resume.tree_sha256
    need(set(payload) == {"metadata", "state", "rng", "adapter_sha256", "integrity_sha256"}
         and payload["integrity_sha256"] == h({k: v for k, v in payload.items() if k != "integrity_sha256"}),
         "EXACT_NATIVE_CP_INTEGRITY")
    meta, state = payload["metadata"], payload["state"]
    contract = meta["contract"]
    need(contract["total_global_steps"] == 2 and contract["sample_count"] == 1 and contract["seed"] == 20260911
         and contract["device_ids"] == [0]
         and meta == backend._hy_motion_full_resume_metadata(contract, step)
         and payload["adapter_sha256"] == h(state["trainable"]), "EXACT_B10_TWO_STEP_CHECKPOINT_CONTRACT")
    return dict(global_step=step, next_global_step=meta["next_global_step"], next_data_epoch=meta["next_data_epoch"],
                next_data_cursor=meta["next_data_cursor"], adapter_SHA256=payload["adapter_sha256"],
                optimizer_SHA256=h({k: v for k, v in state.items() if k.startswith("optimizer")}),
                RNG_SHA256=h(payload["rng"]), contract_SHA256=h(contract), integrity_SHA256=payload["integrity_sha256"])


def run_arm(args, original):
    import torch

    step = original.assigned_step()
    need(torch.version.hip == "6.3.26113" and torch.cuda.device_count() == 1
         and not os.environ.get("TORCH_FORCE_WEIGHTS_ONLY_LOAD"), "EXACT_ORIGINAL_DEVICE_AND_RESTORE_RUNTIME")
    root, kind = args.output, args.mode
    output = root / kind
    need(not output.exists(), "EXCLUSIVE_FRESH_ARM_OUTPUT")
    manifest = json.loads(args.input_manifest.read_bytes())
    need(original.digest(args.input_manifest) == CACHE and
         (manifest["frames"], manifest["feature_dim"], manifest["sample_ids"]) == (128, 201, [SAMPLE])
         and original.digest(args.weights / "HY-Motion-1.0/config.yml") == original.MODEL_CONFIG_SHA,
         "EXACT_B10_TRAIN_ONLY_AND_ORIGINAL_MODEL")
    raw = original.seal_backend((args.framework / original.BACKEND).read_bytes())
    source = instrument(raw)
    projection = root / (kind + "-backend.py")
    with projection.open("xb") as stream:
        stream.write(source)
    sys.path.insert(0, str(args.framework))
    name = "gencuda.backends._paired_hy_motion_training"
    backend = ModuleType(name)
    backend.__file__ = str(projection)
    backend.__package__ = "gencuda.backends"
    backend.load_publisher_pipeline = original.load_publisher_pipeline
    sys.modules[name] = backend
    exec(compile(source, str(projection), "exec"), vars(backend))
    recipe = original.recipe(args.input_manifest, args.qwen, args.clip)
    recipe.update(max_steps=2, checkpoint_steps=[1, 2])
    restored = []
    cp1 = root / "continuous/checkpoint-1/state.pt"
    if kind == "resume":
        continuous = arm(root, "continuous", step)
        expected = continuous["files"]["checkpoint-1/state.pt"]
        need(args.cp1_sha == expected == digest(cp1), "EXACT_FRESH_CONTINUOUS_CP1_ONLY")
        recipe["resume_from_checkpoint"] = str(cp1)
        original_assert = backend._assert_hy_motion_full_restored_boundary

        def assert_restored(payload, contract, model, optimizer, progress):
            original_assert(payload, contract, model, optimizer, progress)
            need(not restored, "EXACT_SINGLE_NATIVE_PRE_UPDATE_RESTORE")
            restored.append(dict(checkpoint(backend, payload, 1), checkpoint_SHA256=expected,
                                 native_restored_state_and_RNG_exact=True))

        backend._assert_hy_motion_full_restored_boundary = assert_restored
    result = backend.run_hy_motion_training(args.weights, recipe, output, args.source)
    metrics = result["metrics"]
    records = journal(output, kind)
    need(metrics["measurement_steps"] == len(records) and metrics["steps"] == 2
         and metrics["adapter_sha_before"] == records[0]["adapter_before"]
         and metrics["adapter_sha_after"] == records[-1]["adapter_after"]
         and len(restored) == int(kind == "resume"), "EXACT_NATIVE_ARM_RETURN")
    files = {key: digest(output / key) for key in sorted(ARTIFACTS[kind])}
    states = {str(idx): checkpoint(backend, backend.hy_resume.load_checkpoint(output / f"checkpoint-{idx}/state.pt"), idx)
              for idx in ((1, 2) if kind == "continuous" else (2,))}
    if kind == "resume":
        need(digest(cp1) == args.cp1_sha, "CONTINUOUS_CP1_UNCHANGED_AFTER_RESTORE")
    exclusive(output / "arm.json", dict(arm=kind, step=step, pid=os.getpid(), planned_updates=len(records),
              actual_updates=len(records), records=records, checkpoints=states, files=files,
              source_base_SHA256=ORIGINAL_BACKEND, effective_backend_SHA256=sha256(source).hexdigest(),
              training_manifest_SHA256=CACHE, frames=128, feature_dim=201,
              restored=restored[0] if restored else None, initial_adapter_SHA256=metrics["adapter_sha_before"]))


def launch(args):
    original = original_worker()
    step = original.assigned_step()
    if args.mode != "pair":
        run_arm(args, original)
        return 0
    root = args.output
    root.mkdir(mode=0o700, exist_ok=False)
    exclusive(root / "pair-intent.json", dict(step=step, planned_updates=3, continuous_planned=2, resumed_planned=1))
    keys = ("framework", "source", "weights", "qwen", "clip", "input_manifest", "output")
    flags = [value for name in keys for value in ("--" + name.replace("_", "-"), str(getattr(args, name)))]
    command = [sys.executable, "-B", "-u", str(Path(__file__).resolve())]
    error = None
    phase = "continuous"
    try:
        subprocess.run([*command, phase, *flags], check=True)
        first = arm(root, phase, step)
        phase = "resume"
        subprocess.run([*command, phase, *flags, "--cp1-sha", first["files"]["checkpoint-1/state.pt"]], check=True)
        phase = "compare"
        value = compare(root, step)
    except Exception as exc:
        error = dict(phase=phase, type=type(exc).__name__, message_SHA256=sha256(str(exc).encode()).hexdigest())
        value = dict(case="native_flow_matching_b10_cp1_to2", step=step, planned_updates=3, recovered_exactly=False,
                     actual_updates=None, completed_update_witnesses={})
        for name in ("continuous", "resume"):
            try:
                value["completed_update_witnesses"][name] = len(journal(root / name, name, partial=True))
            except (OSError, ValueError, KeyError):
                value["completed_update_witnesses"][name] = None
    exclusive(root / "pair-result.json", dict(value, error=error))
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)
    return 0 if value["recovered_exactly"] else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pair", "continuous", "resume"))
    for key in ("framework", "source", "weights", "qwen", "clip", "input-manifest", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cp1-sha")
    raise SystemExit(launch(parser.parse_args()))
