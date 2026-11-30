"""Verify restoration of the sealed B10 checkpoint in a new native process."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, "/bundle")
import worker as original


CHECKPOINT_SHA = "3c36d76f54d197a8f28ab564bfdaa6b5237d46fc054b19f125d8097b92fd933f"
EXPORT_SHA = "d018985299201d5bd39d06d2847e545743411d12f1955afd94677ad6875f8da2"
ADAPTER_SHA = "24b4406ce198f97a9f211ac75916f43645403d0f46084b7707e2e963c62919c9"
PROJECTION_SHA = "99915023036852297754fe479fbd9374de26e6750398eec20327e815ee1f3112"


class RestoreComplete(Exception):
    def __init__(self, result):
        super().__init__("sealed checkpoint restored and verified")
        self.result = result


def verify_restore(backend, torch, args):
    checkpoint = args.artifacts / "checkpoint-1/state.pt"
    adapter = args.artifacts / "adapter-final.safetensors"
    original.need(checkpoint.resolve(strict=True) == checkpoint
                  and adapter.resolve(strict=True) == adapter
                  and os.statvfs(args.artifacts).f_flag & os.ST_RDONLY
                  and original.digest(checkpoint) == CHECKPOINT_SHA
                  and original.digest(adapter) == EXPORT_SHA,
                  "EXACT_READONLY_ORIGINAL_6219_ARTIFACTS")
    from safetensors.torch import load_file

    exported = load_file(str(adapter), device="cpu")
    validate = backend._validate_hy_motion_full_resume_payload

    def restore_at_validation(payload, contract, model, optimizer, *, native_rng):
        backend._validate_hy_motion_full_resume_payload = validate
        metadata = validate(payload, contract, model, optimizer, native_rng=native_rng)["metadata"]
        original.need(native_rng and metadata["global_step"] == 1
                      and metadata["completed_optimizer_steps"] == 1 and metadata["next_global_step"] == 2
                      and metadata["next_data_epoch"] == 1 and metadata["next_data_cursor"] == 0
                      and contract["sample_count"] == contract["total_global_steps"] == 1,
                      "EXACT_END_OF_ORIGINAL_ONE_STEP_SCHEDULE")
        before = backend._adapter_sha(model)
        progress, _ = backend._restore_hy_motion_full_resume_payload(payload, contract, model, optimizer)
        backend._assert_hy_motion_full_restored_boundary(payload, contract, model, optimizer, progress)
        after = backend._adapter_sha(model)
        loaded = backend._adapter_state(model)
        original.need(before != after and after == ADAPTER_SHA and set(loaded) == set(exported)
                      and all(value.dtype == exported[name].dtype
                              and value.shape == exported[name].shape
                              and torch.equal(value, exported[name]) for name, value in loaded.items()),
                      "EXACT_RESTORED_ADAPTER_AND_INDEPENDENT_EXPORT")
        raise RestoreComplete(dict(global_step=1, next_global_step=2, next_data_epoch=1, next_data_cursor=0,
                                   restored_adapter_SHA256=after, initial_adapter_SHA256=before,
                                   checkpoint_SHA256=CHECKPOINT_SHA, export_SHA256=EXPORT_SHA,
                                   verified_adapter_tensors=len(loaded), optimizer_and_native_rng_exact=True))

    backend._validate_hy_motion_full_resume_payload = restore_at_validation
    recipe = original.recipe(args.input_manifest, args.qwen, args.clip)
    recipe["resume_from_checkpoint"] = str(checkpoint)
    try:
        backend.run_hy_motion_training(args.weights, recipe, args.output, args.source)
    except RestoreComplete as done:
        original.need(not args.output.exists(), "NO_TRAINING_OUTPUT_OR_STEP_CREATED")
        return done.result
    finally:
        backend._validate_hy_motion_full_resume_payload = validate
    raise RuntimeError("checkpoint restoration exited without its native validation boundary")


def run(args):
    step = original.assigned_step()
    original.need(not args.output.exists()
                  and not os.environ.get("TORCH_FORCE_WEIGHTS_ONLY_LOAD")
                  and original.digest(args.input_manifest) == original.INPUT_MANIFEST_SHA
                  and original.digest(args.weights / "HY-Motion-1.0/config.yml") == original.MODEL_CONFIG_SHA,
                  "EXACT_SEALED_B10_RESTORE_INPUTS")
    import torch

    original.need(torch.version.hip == "6.3.26113" and torch.cuda.device_count() == 1,
                  "EXACT_TARGET_RUNTIME_AND_DEVICE")
    backend, projection = original.load_backend(args.framework, args.output.parent / "hy_motion_backend_projection.py")
    original.need(projection == PROJECTION_SHA, "SAME_ORIGINAL_SEALED_NATIVE_PROJECTION")
    outcome = verify_restore(backend, torch, args)
    return dict(outcome, step=step, case="native_b10_first_checkpoint_reload",
                backend_projection_SHA256=projection, actual_training_forwards=0,
                completed_optimizer_updates=0, formal_case_qualified=False, domain_effect_qualified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("framework", "source", "weights", "qwen", "clip", "input-manifest", "output", "artifacts"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(run(parser.parse_args()), sort_keys=True, allow_nan=False), flush=True)
