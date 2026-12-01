"""Check CP25→100 native ledgers and reopen all retained checkpoints on CPU."""
import argparse
import json
import math
import os
from pathlib import Path
import re

import bridge
import compare_cp20 as original
import input_binding


def ledger(path):
    return [json.loads(line) for line in original.open_pin(path, 16 << 20).splitlines()]


def partial(work):
    def prefix(name):
        try:
            raw = original.open_pin(work / name, 16 << 20)
        except (OSError, ValueError):
            return []
        result = []
        for index, line in enumerate(raw.splitlines()):
            try:
                item = json.loads(line)
                if item["step"] != 26 + index or item["step"] > 100:
                    break
                result.append(item["step"])
            except (ValueError, TypeError, KeyError):
                break
        return result
    intents, actual, committed = [prefix(name) for name in
        ("optimizer-intent.ndjson", "raw-optimizer-return.ndjson", "optimizer-return.ndjson")]
    return dict(verified_optimizer_returns=len(actual), verified_scheduler_returns=len(committed),
                accounted_update_ordinals=committed, uncertain_update_ordinals=sorted(set(intents) - set(actual)),
                missing_or_incomplete_updates=75-len(committed), checkpoint_claimed=False)


def evidence(science, audit, parent, records):
    wanted = list(range(26, 101))
    bridge.need([row["global_step"] for row in science] == [row["step"] for row in audit] == wanted,
                "EXACT_75_NATIVE_ADAMW_AND_TRAINER_ROWS")
    chain, order = parent.get("parameters_SHA256"), None
    for row, seen in zip(science, audit, strict=True):
        step = row["global_step"]
        epoch, position = divmod(step - 1, 7)
        sample = row["sample_witness"]
        before, after = seen["parameters_before_SHA256"], seen["parameters_after_SHA256"]
        bridge.need(all(re.fullmatch("[0-9a-f]{64}", d) for d in (before, after)) and before != after
                    and seen["parameters_changed"] is True
                    and (chain is None or before == chain) and seen["applied_LR"] == seen["after_scheduler_LR"] == [bridge.LR]
                    and math.isfinite(row["loss"]) and math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0
                    and row["forward_devices"] == dict(input="cuda:0", output="cuda:0", trainable_parameters=["cuda:0"])
                    and sample == seen["sample_witness"] and (sample["epoch"], sample["batch_index"]) == (epoch, position)
                    and all(re.fullmatch("[0-9a-f]{64}", v) for v in sample["tensors"].values())
                    and set(sample["tensors"]) == {"pixel_values", "input_ids_one", "input_ids_two"},
                    "EXACT_POSITIVE_ACTUAL_LR_PARAMETER_SAMPLE_AND_FINITE_FORWARD")
        [idx] = sample["sample_ids"]
        bridge.need(type(idx) is int and 0 <= idx < 7 and sample["samples"] == [records[idx]], "EXACT_FROZEN_SEVEN_ROWS")
        if step == 26:
            order = list(parent["data"]["order"][:4])
            bridge.need(parent["data"]["order"][position] == idx, "EXACT_FIRST_EXPOSURE_FROM_RESTORED_CP25")
        elif position == 0:
            order = []
        if epoch == 3:
            bridge.need(parent["data"]["order"][position] == idx, "EXACT_REMAINING_PARENT_PERMUTATION")
        order.append(idx)
        if position == 6:
            bridge.need(sorted(order) == list(range(7)), "EXACT_COMPLETE_NATIVE_EPOCH_PERMUTATION")
        chain = after
    return chain


def read_state(helper, directory, step, parent_contract=None):
    pins = original.checkpoint_pins(directory)
    manifest, state = original.state(helper, directory, step)
    if parent_contract is not None:
        bridge.horizon(parent_contract, manifest["contract"])
    bridge.lr_state(state, step)
    import numpy as np
    import random
    from safetensors.torch import load_file
    import torch

    for name, key in (("optimizer.bin", "optimizer"), ("scheduler.bin", "scheduler")):
        bridge.need(helper.state_sha(helper.restricted_load(directory / name)) == helper.state_sha(state[key]),
                    "EXACT_INDEPENDENT_OPTIMIZER_AND_SCHEDULER_PAYLOAD")
    bridge.need(helper.state_sha(load_file(str(directory / "pytorch_lora_weights.safetensors"), device="cpu"))
                == helper.state_sha(state["adapter"]), "EXACT_INDEPENDENT_NATIVE_ADAPTER_VALUES")
    rng = helper.restricted_load(directory / "random_states_0.pkl", numpy_rng=True)
    bridge.need(set(rng) == {"step", "random_state", "numpy_random_seed", "torch_manual_seed", "torch_cuda_manual_seed"},
                "EXACT_ORIGINAL_ACCELERATE_RNG_PRODUCER")
    decoded = dict(python=rng["random_state"], numpy=rng["numpy_random_seed"],
                   torch_cpu=rng["torch_manual_seed"], hip=rng["torch_cuda_manual_seed"])
    random.Random().setstate(decoded["python"])
    np.random.RandomState(0).set_state(decoded["numpy"])
    torch.Generator(device="cpu").set_state(decoded["torch_cpu"])
    gpu = decoded["hip"]
    bridge.need(type(gpu) is list and len(gpu) == 1 and type(gpu[0]) is torch.Tensor and
                gpu[0].device.type == "cpu" and gpu[0].dtype == torch.uint8 and tuple(gpu[0].shape) == (16,)
                and rng["step"] == state["accelerator_step"]
                and helper.state_sha(decoded) == helper.state_sha(state["rng"]), "EXACT_INDEPENDENT_RNG_PAYLOAD")
    bridge.need(pins == original.checkpoint_pins(directory), "EXACT_STABLE_REOPENED_CP_BOUNDARY")
    return {"step": step, "native_state_SHA256": manifest["state_sha256"], "files": pins,
            "adapter_SHA256": pins["pytorch_lora_weights.safetensors"]["SHA256"]}, state


def inspect(original_run, current, helper, archive, data):
    path = original.original_path(original_run, archive, 25)
    parent_manifest, parent = original.state(helper, path, 25)
    bridge.need(parent_manifest["state_sha256"] == bridge.PARENT_STATE, "EXACT_ORIGINAL_CP25_NATIVE_STATE")
    bridge.lr_state(parent, 25)
    pre = json.loads(original.open_pin(current / "preupdate-witness.json", 4 << 20))
    bridge.need(pre["completed_step"] == 25 and pre["next_step"] == 26 and pre["restored_full_state_exact"] is True
                and pre["state_sha256"] == pre["restored"]["state_sha256"] == bridge.PARENT_STATE
                and pre["restored"]["manifest_sha256"] == helper.file_sha(path / helper.MANIFEST),
                "EXACT_SEALED_NATIVE_RESTORED_CP25")
    preupdate = current / "preupdate-state.pt"
    bridge.need(original.open_pin(preupdate, 128 << 20, keep=False)["SHA256"] == pre["file_sha256"]
                and helper.state_sha(helper.restricted_load(preupdate, numpy_rng=True)) == bridge.PARENT_STATE,
                "EXACT_INDEPENDENT_PREUPDATE_PAYLOAD_RESTORE")
    audit = ledger(current.parent / "optimizer-return.ndjson")
    intent = ledger(current.parent / "optimizer-intent.ndjson")
    raw = ledger(current.parent / "raw-optimizer-return.ndjson")
    bridge.need(len(intent) == len(raw) == len(audit) == 75
                and all(r == {key: a[key] for key in r} and i == {key: r[key] for key in i}
                        for i, r, a in zip(intent, raw, audit, strict=True)), "EXACT_75_EXCLUSIVE_NATIVE_UPDATE_JOURNALS")
    end_parameters = evidence(ledger(current / "steps.ndjson"), audit,
                              {**parent, "parameters_SHA256": helper.state_sha(parent["parameters"])}, data["records"])
    bridge.need({x.name for x in current.glob("checkpoint-*")} ==
                {f"checkpoint-{step}" for step in bridge.CHECKPOINTS}, "EXACT_RETAINED_THREE_CHECKPOINTS")
    states = {}
    for step in bridge.CHECKPOINTS:
        receipt, saved = read_state(helper, current / f"checkpoint-{step}", step, parent_manifest["contract"])
        bridge.need(all(count >= before for count, before in
                        ((saved["parameter_update_counts"][name], start)
                         for name, start in parent["parameter_update_counts"].items()))
                    and helper.state_sha(saved["parameters"]) == audit[step-26]["parameters_after_SHA256"],
                    "EXACT_READER_PARAMETER_AND_ADAMW_COUNTER_ANCESTRY")
        states[str(step)] = receipt
    bridge.need(helper.state_sha(saved["parameters"]) == end_parameters and states["100"]["adapter_SHA256"] !=
                archive["cp25_candidate"]["SHA256"], "EXACT_CHANGED_FINAL_ADAPTER")
    from safetensors.torch import load_file
    bridge.need(helper.state_sha(load_file(str(current / "pytorch_lora_weights.safetensors"), device="cpu"))
                == helper.state_sha(saved["adapter"]), "EXACT_EXPORTED_FINAL_ADAPTER_VALUES")
    return dict(passed=True, planned_updates=75, actual_updates=75, step_first=26, step_final=100,
                source_state_SHA256=bridge.PARENT_STATE, restored_full_state_exact=True, input_rows=7,
                frames_or_holdout_scored=0, new_updates_here=0, retained_checkpoints=states, formal_domain_credit=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("original", "archive", "helper", "input", "input-proof"):
        parser.add_argument("--" + item, type=Path, required=True)
    for item in ("resume", "owner-outcome"):
        parser.add_argument("--" + item, type=Path)
    parser.add_argument("--owner-outcome-sha")
    parser.add_argument("--preflight-cp25", action="store_true")
    args = parser.parse_args()
    bridge.need((args.preflight_cp25 and args.resume is args.owner_outcome is args.owner_outcome_sha is None)
                or (not args.preflight_cp25 and args.resume and args.owner_outcome and
                    re.fullmatch("[0-9a-f]{64}", args.owner_outcome_sha or "")),
                "EXACT_CP25_PREFLIGHT_OR_INDEPENDENT_CP100_AND_OWNER")
    bridge.need(os.environ.get("SLURM_STEP_ID", "").isdecimal() and os.environ.get("SLURM_JOB_ID", "").isdecimal()
                and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
                and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0")
                and all(os.environ.get(k) == "-1" for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")),
                "EXACT_INDEPENDENT_MASKED_ZERO_GRES_NUMERIC_STEP")
    job, step = os.environ["SLURM_JOB_ID"], os.environ["SLURM_STEP_ID"]
    mounts = (args.original, args.archive, args.helper, args.input, args.input_proof)
    if not args.preflight_cp25:
        mounts += (args.resume, args.owner_outcome)
    bridge.need(re.search(rf"/job_{job}(?:\.scope)?/step_{step}(?:\.scope)?(?:/|$)", Path("/proc/self/cgroup").read_text())
                and all(os.statvfs(path).f_flag & os.ST_RDONLY for path in mounts),
                "EXACT_CPU_CGROUP_AND_READONLY_CUSTODY")
    import torch

    def blocked(*_args, **_kwargs):
        raise PermissionError("NO_DEVICE_INITIALIZATION_IN_CP100_READER")

    bridge.need(not torch.cuda.is_initialized(), "EXACT_CPU_NO_INITIALIZED_DEVICE")
    torch.cuda._lazy_init = torch.cuda.set_rng_state = torch.cuda.set_rng_state_all = blocked
    torch.serialization.clear_safe_globals()
    archive = original.original_archive(args.archive)
    helper = original.read_helper(args.helper, archive)
    data = input_binding.bind_data(args.input, args.input_proof, original.INPUT, decode=False)
    if args.preflight_cp25:
        path = original.original_path(args.original, archive, 25)
        receipt, state = read_state(helper, path, 25)
        manifest = helper.preflight(path)
        plan = manifest["contract"]["plan"]
        bridge.need(receipt["native_state_SHA256"] == bridge.PARENT_STATE and manifest["contract"]["data"] == data
                    and (plan["max_train_steps"], plan["num_train_epochs"], plan["lr_scheduler"], plan["lr_warmup_steps"])
                    == (25, 4, "constant", 0), "EXACT_ARCHIVED_CP25_CONSTANT_POSITIVE_PRECONDITION")
        result = dict(passed=True, CP25=receipt, scheduler=dict(LR=bridge.lr_state(state, 25), last_epoch=25,
                      scheduler_step_count=26), next_cursor=[3, 4], next_row=state["data"]["order"][4],
                      actual_optimizer_updates_here=0, device_RNG_applied=False, GPU_GO=False)
    else:
        raw = original.open_pin(args.owner_outcome, 2 << 20)
        bridge.need(original.stamp(raw)["SHA256"] == args.owner_outcome_sha, "EXACT_ORIGINAL_OWNER_OUTCOME")
        owner = json.loads(raw)
        request, gpu = owner["request"], owner["gpu_accounting"]
        bridge.need(gpu[0] == owner["gpu_step"] and gpu[1] == "sdxl-seven-cp25to100-" + request[:12]
                    and gpu[2:4] == ["COMPLETED", "0:0"] and gpu[5] == "f13r1n19"
                    and set(gpu[6].split(",")) in ({"cpu=8", "gres/dcu=1", "mem=62.50G", "node=1"},
                                                  {"cpu=8", "gres/dcu=1", "mem=64000M", "node=1"})
                    and owner["passed"] is owner["clean_post"] is True and owner["planned_updates"] == 75
                    and all(re.fullmatch(r"1103606\.\d+", owner[key]) for key in ("pre_step", "gpu_step", "post_step"))
                    and int(owner["pre_step"].split(".")[1]) < int(owner["gpu_step"].split(".")[1])
                    < int(owner["post_step"].split(".")[1]), "EXACT_COMPUTE_AND_INDEPENDENT_POST_OWNER_CHAIN")
        result = inspect(args.original, args.resume, helper, archive, data)
        bridge.need(result["retained_checkpoints"] == owner["native_result"]["retained_checkpoints"],
                    "EXACT_REOPENED_AND_ORIGINAL_OWNER_CHECKPOINT_PINS")
        result.update(request=request, original_native_GPU_step=gpu[0], original_post_step=owner["post_step"])
    bridge.need(not torch.cuda.is_initialized(), "EXACT_FINAL_CPU_NO_INITIALIZED_DEVICE")
    print(json.dumps(dict(result, actual_zero_GRES_step=f"{job}.{step}"), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
