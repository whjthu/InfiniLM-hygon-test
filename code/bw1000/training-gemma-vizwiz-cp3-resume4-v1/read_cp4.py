"""Independent masked readback of the native VizWiz CP4 and all rank evidence."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import socket
import sys

from freeze_inputs import CORE, MEMBERS, LR_AFTER4, LR4, ORIGINAL, check_file, need, read


def terminal(doc, request, cpu):
    need(doc["request"] == request and doc["independent_post_clear"] is True, "EXACT_SCOPE_POST_AUTHORITY")
    rows = doc["exact_accounting"]
    gpu, post = rows["gpu"], rows["post"]
    for role, row in (("gpu", gpu), ("post", post)):
        need(len(row) == 9 and re.fullmatch(r"1103606\.[0-9]+", row[0]) and
             row[0] not in {"1103606.6289", "1103606.6290", "1103606.6291", cpu}
             and row[1] == "gemma-vizwiz-cp3-resume4-" + request[:12] + "-" + role
             and row[2:4] == ["COMPLETED", "0:0"] and row[5] == "f13r1n12", "EXACT_NEW_ROLE_TERMINAL")
    need(gpu[7] <= gpu[8] <= post[7] <= post[8]
         and gpu[6] == "cpu=64,gres/dcu=8,mem=224000M,node=1"
         and post[6] == "cpu=2,mem=4G,node=1", "EXACT_NEW_GPU_AND_CLEAN_POST_CHRONOLOGY")
    return gpu[0], post[0]


def join(loaded, rank_data, binding):
    need(loaded["state"]["global_step"] == 4 and loaded["state"]["max_steps"] == 25
         and loaded["state"]["epoch"] == .16 and loaded["state"]["train_batch_size"] == 1
         and len(rank_data) == 8 and set(loaded["RNG"]) == set(range(8)), "EXACT_NATIVE_CP4_EPOCH_AND_EIGHT_RNG")
    request = binding["request"]
    for rank, (report, saved, before, native_rng) in enumerate(rank_data):
        expected = binding["expected_rank_state"][rank]
        step = report["update"]
        evidence = step["native_optimizer"]
        rate = evidence["learning_rates"]
        slots = [{k: item[k] for k in ("logical", "physical", "source_line_SHA256")} for item in report["inputs"]]
        need(report["request"] == saved["request"] == before["request"] == request
             and rank == report["rank"] == saved["rank"] == before["rank"] == native_rng["rank"]
             and slots == binding["first16_by_rank"][rank][12:] and len(report["outputs"]) == 4
             and report["global_step"] == saved["global_step"] == step["step"] == evidence["global_step"] == 4
             and report["source_step"] == before["source_step"] == 3 and report["optimizer_updates"] == 1
             and report["nominal_steps"] == 25 and report["saved_checkpoints"] == [4]
             and before["current_values_verified"] is report["RNG_restored"] is native_rng["native_call_returned"] is True
             and before["expected_skip"] == report["skip_batches_observed"] == 12
             and native_rng["hash"] == expected["RNG"]
             and all(before["original_state"][k] == expected[k] for k in ("adapter", "optimizer", "scheduler"))
             and rate and all(x == LR4 for x in rate)
             and step["native_scheduler"]["rates"] == [LR_AFTER4] * len(rate)
             and step["native_scheduler"]["last_epoch"] == 4 and step["native_scheduler"]["step_count"] == 5
             and step["native_scheduler"]["state"] == loaded["scheduler"]
             and len(evidence["counters"]) == 476 and all(counter == 4 for counter in evidence["counters"])
             and evidence["gradient"]["finite"] is True and evidence["gradient"]["l2"] > 0
             and evidence["delta"]["changed_elements"] > 0
             and all(loaded[k] == saved[k] == step["state"][k] for k in ("adapter", "optimizer", "scheduler"))
             and loaded["adapter"] != expected["adapter"] and loaded["RNG"][rank] == saved["RNG"],
             "EXACT_NATIVE_STEP4_ALL_RANKS_AND_FOUR_SLOTS")


def run(args):
    idx = os.environ.get("SLURM_STEP_ID", "")
    step = "1103606." + idx
    need(idx.isdecimal() and os.environ.get("SLURM_JOB_ID") == "1103606"
         and socket.gethostname().split(".")[0] == "f13r1n12"
         and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
         and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0")
         and all(os.environ.get(k) == "-1" for k in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"))
         and re.search(rf"/job_1103606(?:\.scope)?/step_{idx}(?:\.scope)?(?:/|$)",
                       Path("/proc/self/cgroup").read_text(), re.MULTILINE), "EXACT_NEW_ZERO_GRES_NUMBERED_CP4_READER")
    gpu, post = terminal(read(args.terminal, args.terminal_sha), args.request, step)
    binding = read(args.binding, args.binding_sha)
    need(binding["request"] == args.request != ORIGINAL and re.fullmatch("[0-9a-f]{32}", args.request)
         and binding["schema"] == "vizwiz-native-cp3-resume4-inputs-v1"
         and args.train == Path("/vizwiz-cp4-output") and args.train.resolve(strict=True) == args.train
         and os.statvfs(args.train).f_flag & os.ST_RDONLY, "EXACT_MOUNTED_CP4_OUTPUT_AND_BINDING")
    checkpoint = args.train / "checkpoint-4"
    paths = list(checkpoint.iterdir())
    names = {path.name for path in paths}
    need(CORE <= names <= MEMBERS and {p.name for p in args.train.glob("checkpoint-*")} == {"checkpoint-4"},
         "EXACT_SOLE_CP4_INVENTORY_AND_ALL_EIGHT_RNG")
    pins = {name: check_file(checkpoint / name, 256 << 20)[0] for name in sorted(names)}
    sys.path.insert(0, "/vizwiz-framework")
    from vlm.runtime.resume_witness import pinned_checkpoint
    import torch

    need(not torch.cuda.is_initialized(), "NO_DEVICE_INIT_BEFORE_CP4_READ")

    def deny():
        raise PermissionError("NO_DEVICE_INIT_DURING_CPU_CP4_READ")

    torch.cuda._lazy_init = deny
    torch.serialization.clear_safe_globals()
    loaded = pinned_checkpoint(checkpoint, {key: pins[key] for key in CORE}, 8)
    ranks = []
    for rank in range(8):
        base = args.train / "resume4-witness" / f"rank-{rank:02d}"
        ranks.append(tuple(read(base / name) for name in
                     ("result.json", "checkpoint-4-state.json", "restored-cp3.json", "restored-rng.json")))
    join(loaded, ranks, binding)
    need(not torch.cuda.is_initialized() and
         all(check_file(checkpoint / name, 256 << 20)[0] == pins[name] for name in sorted(pins)),
         "EXACT_STABLE_INDEPENDENT_CP4_CPU_READBACK")
    return dict(request=args.request, step=step, gpu=gpu, post=post, rank_count=8, forwards=32,
                optimizer_updates=1, CP4_pins=pins, independent_CPU_checkpoint_verified=True,
                device_rng_applied_by_reader=False, domain_effect_verified=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for option in ("binding", "terminal", "train"):
        ap.add_argument("--" + option, type=Path, required=True)
    for option in ("binding-sha", "terminal-sha", "request"):
        ap.add_argument("--" + option, required=True)
    import json
    print(json.dumps(run(ap.parse_args()), sort_keys=True, allow_nan=False))
