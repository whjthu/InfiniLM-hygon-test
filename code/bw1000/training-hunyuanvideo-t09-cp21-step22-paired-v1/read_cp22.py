"""Independent zero-GRES readback of the original ancestors and two CP22 states."""
import argparse
from pathlib import Path
import json
import os
import re
import socket
import sys

from guest import FRAMEWORK
from pair import CP20, CP20_PIN, PROVIDER_SHA, ROOT, need, pinned
import promotion as step22


def exact_role(row, label, role):
    first = {"gpu": {"cpu=8", "gres/dcu=1", "mem=125G", "node=1"},
             "post": {"cpu=1", "mem=1G", "node=1"}}
    alt = {"gpu": {"cpu=8", "gres/dcu=1", "mem=128000M", "node=1"},
           "post": {"cpu=1", "mem=1024M", "node=1"}}
    need(type(row) is list and len(row) == 9 and re.fullmatch(r"1103606\.[0-9]+", row[0])
         and int(row[0].split(".")[1]) > 6311 and row[1:4] == [label + "-" + role, "COMPLETED", "0:0"]
         and row[5] == step22.NODE and len(row[6].split(",")) == len(first[role])
         and set(row[6].split(",")) in (first[role], alt[role]) and row[7] <= row[8],
         "EXACT_NEW_INDEPENDENT_GPU_AND_PHYSICAL_POST_ACCOUNTING")


def cpu_site():
    number = os.environ.get("SLURM_STEP_ID", "")
    job = step22.PARENT
    need(number.isdecimal() and int(number) > 6311 and os.environ.get("SLURM_JOB_ID") == job
         and socket.gethostname().split(".")[0] == step22.NODE
         and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
         and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "(null)", "0")
         and all(os.environ.get(key) == "-1" for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
         and any(f"/job_{job}/step_{number}/" in row + "/" for row in Path("/proc/self/cgroup").read_text().splitlines()),
         "EXACT_INDEPENDENT_ZERO_GRES_CP22_STEP")
    return job + "." + number


def inspect(provider, original, prior, original_cpu, summary, location):
    implementation = summary["implementation"]
    reports = {}
    for arm in step22.ARM_PINS:
        before, incoming = step22.load_arm(provider, original, prior, original_cpu, arm)
        expected = step22.output_contract(provider, original, incoming, implementation, arm)
        folder = location / arm
        item = summary["arms"][arm]
        record = dict(global_step=22, arm=arm, factor=1., applied_lr=[step22.LR])
        need(step22.read_json(folder / "result.json", 16384) == item
             and all(step22.read_json(folder / (name + ".json"), 16384) == record
                     for name in ("optimizer-intent", "optimizer-returned")), "EXACT_CP22_ARM_RESULT_AND_MUON_RETURN")
        path = folder / "checkpoint-22/state.pt"
        stamp = (item["checkpoint_bytes"], item["checkpoint_SHA256"])
        pinned(path, 32 << 20, stamp)
        cp = provider.load_checkpoint(path)
        pinned(path, 32 << 20, stamp)
        step22.integrity(provider, cp, expected, 22)
        provider.common.validate_rng(cp["rng"], expected["device_ids"], native=False)
        old, new = before["state"], cp["state"]
        need(provider.next_coordinate(cp["metadata"]) == step22.AFTER
             and cp["adapter_sha256"] == item["ending_adapter_SHA256"] != before["adapter_sha256"] == item["starting_adapter_SHA256"]
             and item["input_checkpoint_SHA256"] == step22.ARM_PINS[arm][1]
             and provider.tree_sha256(cp["rng"]) == item["ending_RNG_SHA256"]
             and provider.tree_sha256(before["rng"]) == item["before_sampling_RNG_SHA256"]
             and provider.tree_sha256(old["optimizer"]) == item["starting_optimizer_SHA256"]
             and provider.tree_sha256(new["optimizer"]) == item["ending_optimizer_SHA256"]
             and old["optimizer"]["param_groups"] == new["optimizer"]["param_groups"]
             and old["optimizer_parameter_names"] == new["optimizer_parameter_names"]
             and set(old["optimizer"]["state"]) == set(new["optimizer"]["state"])
             and step22.delta(old["trainable"], new["trainable"]) == item["delta"], "EXACT_READBACK_NAMED_MUON_RNG_AND_ADAPTER")
        reports[arm] = dict(global_step=22, checkpoint_bytes=stamp[0], checkpoint_SHA256=stamp[1],
                            adapter_SHA256=cp["adapter_sha256"], optimizer_SHA256=item["ending_optimizer_SHA256"],
                            rng_SHA256=item["ending_RNG_SHA256"], device_state_applied=False)
    need(step22.join(summary["arms"]) is summary["ending_adapters_differ"], "EXACT_RECOMPUTED_PAIR_SUMMARY")
    return reports


def main(args):
    actual = cpu_site()
    request = args.request
    need(re.fullmatch("[0-9a-f]{32}", request) and request != step22.PRIOR_REQUEST, "EXACT_DISTINCT_CP22_SCOPE")
    label = "training-hunyuanvideo-t09-cp22-pair-" + request[:12]
    root = ROOT / "results" / label
    term = step22.read_json(root / "independent-terminal.json", 32768, args.terminal_sha)
    need(term["request"] == request and term["passed"] is term["independent_post_clear"] is True
         and term["planned_updates"] == term["actual_updates"] == 2, "EXACT_NEW_SCOPE_TERMINAL")
    gpu, post = term["gpu"], term["post"]
    exact_role(gpu, label, "gpu")
    exact_role(post, label, "post")
    need(gpu[8] <= post[7] and int(actual.split(".")[1]) > int(post[0].split(".")[1]) > int(gpu[0].split(".")[1]),
         "EXACT_NEW_CPU_READER_AFTER_ORIGINAL_NUMBERED_GPU_POST")
    location = root / "outputs/hunyuanvideo-1.5/train" / label / "step22-paired"
    summary = step22.read_json(location / "summary.json", 32768, term["summary_SHA256"])
    impl = summary["implementation"]
    need(summary["nominal_steps"] == 25 and summary["valid_arms"] == summary["planned_updates"] == summary["planned_arms"] == 2
         and summary["step"] == 22 and impl["request"] == request and impl["actual_gpu_step"] == gpu[0]
         and impl["checkpoint_provider"] == PROVIDER_SHA and impl["original_CP21_CPU_stdout_SHA256"] == step22.PRIOR_CPU_PIN
         and set(summary["arms"]) == set(step22.ARM_PINS), "EXACT_SEALED_CP22_GPU_OUTPUT_SCOPE_AND_PINS")
    for name in ("guest.py", "promotion.py", "pair.py"):
        need(pinned(root / "src" / name, 64 << 10)[1][1] == impl[name], "EXACT_READBACK_GPU_IMPLEMENTATION")
    prior, original_cpu = step22.source_proofs(args.original_cpu_stdout)
    source = FRAMEWORK / "generation/src"
    helper = source / "gencuda/hunyuanvideo_resume_checkpoint.py"
    need(pinned(helper, 128 << 10)[1][1] == PROVIDER_SHA, "EXACT_ORIGINAL_T09_PROVIDER_PIN")
    sys.path.insert(0, str(source))
    from gencuda import hunyuanvideo_resume_checkpoint as provider
    import torch

    def deny_device(*_args, **_kwargs):
        raise PermissionError("NO_DEVICE_INIT_IN_CP22_READER")

    need(Path(provider.__file__) == helper and not torch.cuda.is_initialized(), "EXACT_CPU_PROVIDER")
    torch.cuda._lazy_init = deny_device
    base = provider.load_checkpoint(CP20)
    original = base["metadata"]["contract"]
    step22.integrity(provider, base, original, 20)
    reports = inspect(provider, original, prior, original_cpu, summary, location)
    pinned(CP20, CP20_PIN[0], CP20_PIN)
    need(not torch.cuda.is_initialized(), "EXACT_ZERO_DEVICE_INITIALIZATIONS")
    return dict(request=request, actual_zero_GRES_step=actual, prior_CP21_GPU=step22.PRIOR_GPU,
                original_CP21_reader=step22.PRIOR_READER, native_CP22_GPU=gpu[0],
                independently_reopened_CP22_files=2, planned_optimizer_updates=2, CPU_optimizer_updates=0,
                ending_adapters_differ=summary["ending_adapters_differ"], arms=reports,
                device_restore_verified=False, domain_effect_verified=False, passed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--terminal-sha", required=True)
    parser.add_argument("--original-cpu-stdout", required=True, type=Path)
    print(json.dumps(main(parser.parse_args()), sort_keys=True, allow_nan=False))
