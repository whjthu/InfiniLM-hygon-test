"""Independent comparison of the seven-row CP10 replay against the .5780 run."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import stat

ARCHIVE = "c673a90e8b7c6c802744f5ec8bbb922d5cfafaf2b572300afa5eb066d740c84f"
INPUT = "d8b838b271078ba2285d7987856da18719bb28ca9cccc9bd8b2da52467465141"
ORIGINAL = "sdxl-seven-row-native-full25-ca9dab66b1504d869c9facdce00e8495"
PREFIX = "sdxl-seven-row-native-cp10-to20-"
MEMBERS = {"genmlu-checkpoint.json", "genmlu-state.pt", "optimizer.bin", "scheduler.bin",
           "random_states_0.pkl", "pytorch_lora_weights.safetensors"}
FIELDS = ("sample_witness", "loss", "grad_norm")


def need(ok, code):
    if not ok:
        raise ValueError(code)


def stamp(raw):
    return {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}


def open_pin(path, cap, expected=None, keep=True):
    need(path.is_absolute() and path.resolve(strict=True) == path, "CANONICAL_ARTIFACT")
    first = path.lstat()

    def identity(row):
        return row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns, row.st_ctime_ns if os.name == "posix" else None

    need(stat.S_ISREG(first.st_mode) and 0 < first.st_size <= cap, "BOUNDED_REGULAR_ARTIFACT")
    hasher = sha256()
    size, chunks = 0, []
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)), "rb") as stream:
        before = os.fstat(stream.fileno())
        need(identity(first) == identity(before), "EXACT_OPEN_ARTIFACT")
        while block := stream.read(1 << 20):
            size += len(block)
            need(size <= cap, "ARTIFACT_SIZE_BOUND")
            hasher.update(block)
            if keep:
                chunks.append(block)
        after = os.fstat(stream.fileno())
    pin = {"bytes": size, "SHA256": hasher.hexdigest()}
    need(identity(first) == identity(after) == identity(path.lstat())
         and size == first.st_size and (expected is None or pin == expected), "EXACT_ARTIFACT_PIN")
    return b"".join(chunks) if keep else pin


def original_archive(path):
    raw = open_pin(path, 128 << 10)
    need(stamp(raw)["SHA256"] == ARCHIVE, "EXACT_ORIGINAL_5780_ARCHIVE")
    doc = json.loads(raw)
    need(doc["slurm"]["rows"][1][:4] == ["1103606.5780", "sdxl-seven-full25-ca9dab66b150", "COMPLETED", "0:0"],
         "EXACT_ORIGINAL_NATIVE_TERMINAL")
    return doc


def original_path(root, archived, step):
    need(root.name == "continuous" and root.parent.name == "once" and root.parent.parent.name == "durable"
         and root.parent.parent.parent.name == ORIGINAL, "EXACT_ORIGINAL_CONTINUOUS_PATH")
    path = root/f"checkpoint-{step}"
    pins = archived["independent_readback"]["checkpoint_artifacts"][f"continuous/checkpoint-{step}"]
    checkpoint_pins(path, pins)
    return path


def checkpoint_pins(path, expected=None):
    need(path.resolve(strict=True) == path and {item.name for item in path.iterdir()} == MEMBERS,
         "EXACT_SIX_NATIVE_CHECKPOINT_MEMBERS")
    if expected is not None:
        need(set(expected) == MEMBERS, "EXACT_ARCHIVED_SIX_MEMBERS")
    return {name: open_pin(path / name, 64 << 20, None if expected is None else expected[name], keep=False)
            for name in sorted(MEMBERS)}


def read_helper(path, archive):
    pin = archive["native_result"]["source_SHA256"]["sdxl_hip_checkpoint.py"]
    need(path.name == "sdxl_hip_checkpoint.py" and stamp(open_pin(path, 1 << 20))["SHA256"] == pin,
         "EXACT_HISTORIC_HIP_CHECKPOINT_HELPER")
    spec = spec_from_file_location("sdxl_cp10to20_pinned_reader", path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def state(helper, path, step):
    doc = helper.preflight(path)
    payload = helper.restricted_load(path / helper.STATE, numpy_rng=True)
    value = payload["state"]
    need(doc["step"] == payload["step"] == step and doc["next_step"] == step + 1
         and payload["contract"] == doc["contract"] and helper.state_sha(value) == doc["state_sha256"],
         "EXACT_RESTRICTED_FULL_STATE")
    helper.validate_cursor(value["data"], 7)
    ep, taken = divmod(step - 1, 7)
    need((value["data"]["epoch"], value["data"]["consumed"]) == (ep, taken+1), "EXACT_NATIVE_CURSOR")
    return doc, value


def compare_updates(continuous, resumed):
    need([r["global_step"] for r in continuous] == list(range(1,26))
         and [r["global_step"] for r in resumed] == list(range(11,21)), "COMPLETE_EXACT_10_UPDATE_DENOMINATOR")
    diffs = {str(new["global_step"]): [key for key in FIELDS if old[key] != new[key]]
             for old,new in zip(continuous[10:20], resumed, strict=True)}
    return {key: value for key, value in diffs.items() if value}


def partial_steps(path):
    try:
        raw = open_pin(path, 2 << 20)
    except (FileNotFoundError, OSError, ValueError):
        return []
    steps = []
    for row in raw.splitlines():
        try:
            step = json.loads(row)["global_step"]
        except (ValueError, KeyError, TypeError):
            break
        if step != len(steps) + 11 or step > 20:
            break
        steps.append(step)
    return steps


def verify(original, resume, archive, helper, check_updates, records):
    cp10 = original_path(original, archive, 10)
    cp20 = original_path(original, archive, 20)
    old_ledger = open_pin(original/"steps.ndjson", 2 << 20, archive["training_ledgers"]["continuous"]["file"])
    new_ledger = open_pin(resume/"steps.ndjson", 2 << 20)
    new_rows = check_updates(new_ledger, 11, 20, records)
    different = compare_updates(check_updates(old_ledger, 1, 25, records), new_rows)
    before, _ = state(helper, cp10, 10)
    reference, old_state = state(helper, cp20, 20)
    current_path = resume/"checkpoint-20"
    new_files = checkpoint_pins(current_path)
    current, new_state = state(helper, current_path, 20)
    need(new_files == checkpoint_pins(current_path), "NEW_CHECKPOINT_STABLE_DURING_COMPARISON")
    need(before["contract"] == reference["contract"] == current["contract"] and set(old_state) == set(new_state),
         "EXACT_UNCHANGED_NOMINAL25_CHECKPOINT_CONTRACT")
    restores = json.loads(open_pin(resume/"preupdate-witness.json", 4 << 20))
    need(Path(restores["restored"]["path"]).name == "checkpoint-10"
         and restores["completed_step"] == 10 and restores["next_step"] == 11
         and restores["restored_full_state_exact"] is True and restores["state_sha256"] ==
         restores["restored"]["state_sha256"] == before["state_sha256"]
         and restores["restored"]["manifest_sha256"] ==
         archive["independent_readback"]["checkpoint_artifacts"]["continuous/checkpoint-10"]["genmlu-checkpoint.json"]["SHA256"],
         "EXACT_ACTUAL_CP10_RESTORE_WITNESS")
    state_fields = {key: {"original_SHA256": helper.state_sha(old_state[key]),
                          "resumed_SHA256": helper.state_sha(new_state[key])} for key in sorted(old_state)}
    equal = all(row["original_SHA256"] == row["resumed_SHA256"] for row in state_fields.values())
    standalone = {}
    for name, key in (("optimizer.bin", "optimizer"), ("scheduler.bin", "scheduler")):
        left = helper.state_sha(helper.restricted_load(cp20 / name))
        right = helper.state_sha(helper.restricted_load(current_path / name))
        need(left == state_fields[key]["original_SHA256"] and right == state_fields[key]["resumed_SHA256"],
             "EXACT_STANDALONE_OPTIMIZER_SCHEDULER_VS_FULL_STATE")
        standalone[name] = left == right
    from safetensors.torch import load_file
    name = "pytorch_lora_weights.safetensors"
    left = helper.state_sha(load_file(str(cp20/name), device="cpu"))
    right = helper.state_sha(load_file(str(current_path/name), device="cpu"))
    need(left == state_fields["adapter"]["original_SHA256"] and right == state_fields["adapter"]["resumed_SHA256"],
         "EXACT_STANDALONE_ADAPTER_VS_FULL_STATE")
    standalone[name] = left == right
    name = "random_states_0.pkl"
    def rng(path, full):
        rng_file = helper.restricted_load(path / name, numpy_rng=True)
        need(set(rng_file) == {"step", "random_state", "numpy_random_seed", "torch_manual_seed",
                               "torch_cuda_manual_seed"}, "EXACT_ORIGINAL_ACCELERATE_RNG_PRODUCER")
        decoded = {"python": rng_file["random_state"], "numpy": rng_file["numpy_random_seed"],
                   "torch_cpu": rng_file["torch_manual_seed"], "hip": rng_file["torch_cuda_manual_seed"]}
        import torch
        gpu_rng = decoded["hip"]
        need(type(gpu_rng) is list and len(gpu_rng) == 1 and type(gpu_rng[0]) is torch.Tensor
             and gpu_rng[0].device.type == "cpu" and gpu_rng[0].dtype == torch.uint8
             and tuple(gpu_rng[0].shape) == (16,), "HIP_RNG_STORED_CPU_BYTES_ONLY")
        need(rng_file["step"] == full["accelerator_step"] and helper.state_sha(decoded) == helper.state_sha(full["rng"]),
             "EXACT_STANDALONE_ACCELERATE_RNG_VS_FULL_STATE")
        return helper.state_sha(decoded)
    standalone[name] = rng(cp20, old_state) == rng(current_path, new_state)
    need(checkpoint_pins(current_path) == new_files, "CP20_MEMBERS_STILL_EXACT_AFTER_STANDALONE_READBACK")
    reference_files = archive["independent_readback"]["checkpoint_artifacts"]["continuous/checkpoint-20"]
    wire_equal = {name: new_files[name] == reference_files[name] for name in sorted(MEMBERS)}
    return {"passed": not different and equal and all(standalone.values()) and reference["state_sha256"] == current["state_sha256"],
            "source_checkpoint_step": 10, "final_step": 20, "planned_updates": 10, "actual_updates": len(new_rows),
            "compared_updates": 10, "differing_updates": different, "first_differing_update": min(map(int,different), default=None),
            "restored_full_state_exact": True, "state_fields": state_fields,
            "original_full_state_SHA256": reference["state_sha256"], "resumed_full_state_SHA256": current["state_sha256"],
            "checkpoint_wire_bytes_equal": wire_equal, "standalone_state_value_equal": standalone, "original_checkpoint": reference_files, "resumed_checkpoint": new_files,
            "original_ledger": stamp(old_ledger), "resumed_ledger": stamp(new_ledger), "formal_domain_credit": 0}


def main():
    import input_binding
    parser = argparse.ArgumentParser()
    for key in ("original", "resume", "archive", "helper", "input", "input-proof", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    need(args.resume.name == "resume" and args.resume.parent.parent.parent.name.startswith(PREFIX),
         "EXACT_NEW_RESUME_OUTPUT_NAMESPACE")
    for path in (args.original, args.resume, args.archive, args.helper, args.input, args.input_proof):
        need(os.statvfs(path).f_flag & os.ST_RDONLY, "INDEPENDENT_READONLY_COMPARATOR_INPUTS")
    need(all(os.environ.get(key) == "-1" for key in ("CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES")),
         "INDEPENDENT_CPU_DEVICE_MASKS")
    doc = original_archive(args.archive)
    helper = read_helper(args.helper, doc)
    data = input_binding.bind_data(args.input, args.input_proof, INPUT, decode=True)
    result = verify(args.original, args.resume, doc, helper, input_binding.check_updates, data["records"])
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
