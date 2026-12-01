"""Reopen both exact native CP25 files on CPU after the new physical post."""
import argparse
from pathlib import Path
import os
import re
import json
import socket
import sys

from guest import FRAMEWORK
from pair import CP20, CP20_PIN, PROVIDER_SHA, ROOT, delta, need, pinned
import promotion as cp25


def accounting(row, label, role):
    allowed = ({"cpu=8", "mem=125G", "node=1", "gres/dcu=1"},
               {"cpu=8", "mem=128000M", "node=1", "gres/dcu=1"}) if role == "gpu" else (
               {"cpu=1", "mem=1G", "node=1"}, {"cpu=1", "mem=1024M", "node=1"})
    terms = row[6].split(",")
    need(len(row) == 9 and re.fullmatch("1103606\\.[0-9]+", row[0])
         and row[1:4] == [label + "-" + role, "COMPLETED", "0:0"]
         and row[5] == cp25.NODE and len(terms) == len(set(terms)) and set(terms) in allowed
         and all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", item) for item in row[7:])
         and row[7] <= row[8], "EXACT_INDEPENDENT_GPU_POST_ACCOUNTING")


def cpu_step():
    number = os.environ.get("SLURM_STEP_ID", "")
    need(number.isdecimal() and int(number) > 6439 and os.environ.get("SLURM_JOB_ID") == cp25.PARENT
         and socket.gethostname().split(".")[0] == cp25.NODE
         and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
         and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "(null)", "0")
         and all(os.environ.get(key) == "-1" for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
         and any(f"/job_{cp25.PARENT}/step_{number}/" in row + "/" for row in
                 Path("/proc/self/cgroup").read_text().splitlines()), "EXACT_ZERO_GRES_INDEPENDENT_CP25_STEP")
    return cp25.PARENT + "." + number


def inspect(provider, torch, base, prior, ancestry, summary, path):
    reports, endings = {}, {}
    for arm in cp25.ARM_PINS:
        old, incoming = cp25.load_arm(provider, base, prior, ancestry, arm)
        contract = cp25.output_contract(provider, base, incoming, summary["implementation"], arm)
        folder, record = path / arm, summary["arms"][arm]
        need(cp25.read_json(folder / "result.json", 32768) == record, "EXACT_CP25_ARM_RESULT")
        previous_optimizer = provider.tree_sha256(old["state"]["optimizer"])
        previous_rng = provider.tree_sha256(old["rng"])
        need(record["starting_adapter_SHA256"] == old["adapter_sha256"], "EXACT_CP22_START_ADAPTER")
        for step, result in zip(cp25.STEPS, record["steps"], strict=True):
            journal = folder / f"step-{step}"
            expected = cp25.journal_record(arm, step)
            need(cp25.read_json(journal / "result.json", 32768) == result
                 and all(cp25.read_json(journal / (name + ".json"), 4096) == expected
                         for name in ("optimizer-intent", "optimizer-returned"))
                 and result["starting_optimizer_SHA256"] == previous_optimizer
                 and result["before_sampling_RNG_SHA256"] == previous_rng,
                 "EXACT_PER_STEP_CPU_READBACK_JOURNALS_AND_STATE_CHAIN")
            previous_optimizer, previous_rng = result["ending_optimizer_SHA256"], result["ending_RNG_SHA256"]
        checkpoint = folder / "checkpoint-25/state.pt"
        stamp = (record["checkpoint_bytes"], record["checkpoint_SHA256"])
        pinned(checkpoint, 32 << 20, stamp)
        ending = provider.load_checkpoint(checkpoint)
        pinned(checkpoint, 32 << 20, stamp)
        cp25.integrity(provider, ending, contract, 25)
        provider.common.validate_rng(ending["rng"], contract["device_ids"], native=False)
        before, after = old["state"], ending["state"]
        need(provider.next_coordinate(ending["metadata"]) is None
             and ending["adapter_sha256"] == record["ending_adapter_SHA256"] == record["steps"][-1]["ending_adapter_SHA256"]
             and provider.tree_sha256(after["optimizer"]) == previous_optimizer
             and provider.tree_sha256(ending["rng"]) == previous_rng
             and before["optimizer"]["param_groups"] == after["optimizer"]["param_groups"]
             and before["optimizer_parameter_names"] == after["optimizer_parameter_names"]
             and before["optimizer_implementation"] == after["optimizer_implementation"]
             and before["optimizer_placements"] == after["optimizer_placements"]
             and set(before["optimizer"]["state"]) == set(after["optimizer"]["state"]),
             "EXACT_FINAL_NAMED_MUON_ADAPTER_RNG_AND_NOMINAL_TERMINAL")
        for idx, slot in after["optimizer"]["state"].items():
            prior_slot = before["optimizer"]["state"][idx]
            need(set(slot) == set(prior_slot), "EXACT_CP25_MUON_SLOT_FIELDS")
            for key, value in slot.items():
                if torch.is_tensor(value):
                    need(value.device.type == "cpu" and value.shape == prior_slot[key].shape
                         and value.dtype == prior_slot[key].dtype and bool(torch.isfinite(value).all()),
                         "EXACT_FINITE_CPU_MUON_SLOT")
        endings[arm] = after["trainable"]
        reports[arm] = dict(global_step=25, checkpoint_bytes=stamp[0], checkpoint_SHA256=stamp[1],
                            adapter_SHA256=ending["adapter_sha256"], optimizer_SHA256=previous_optimizer,
                            rng_SHA256=previous_rng, device_state_applied=False)
    differs = cp25.join(summary["arms"])
    distance = (delta(endings["native_rate"], endings["half_rate"]) if differs else
                dict(L2=0., changed_elements=0, trainable_tensors=len(endings["native_rate"])))
    need(differs is summary["ending_adapters_differ"] and distance == summary["ending_adapter_distance"],
         "EXACT_INDEPENDENT_ENDPOINT_DISTANCE")
    return reports


def main(args):
    step, request = cpu_step(), args.request
    need(re.fullmatch("[0-9a-f]{32}", request) and request != cp25.PRIOR_REQUEST, "EXACT_FRESH_CP25_REQUEST")
    label = cp25.LABEL + request[:12]
    root = ROOT / "results" / label
    term = cp25.read_json(root / "independent-terminal.json", 64 << 10, args.terminal_sha)
    need(term["request"] == request and term["passed"] is term["independent_post_clear"] is True
         and term["planned_updates"] == term["actual_updates"] == cp25.PLANNED, "EXACT_SEALED_NEW_GPU_AND_POST")
    gpu, post = term["gpu"], term["post"]
    accounting(gpu, label, "gpu")
    accounting(post, label, "post")
    need(gpu[8] <= post[7] and int(step.split(".")[1]) > int(post[0].split(".")[1]) > int(gpu[0].split(".")[1]),
         "EXACT_INDEPENDENT_CPU_AFTER_POST")
    folder = root / "outputs/hunyuanvideo-1.5/train" / label / "step25-paired"
    summary = cp25.read_json(folder / "summary.json", 64 << 10, term["summary_SHA256"])
    impl = summary["implementation"]
    need(impl["request"] == request and impl["actual_gpu_step"] == gpu[0]
         and impl["checkpoint_provider"] == PROVIDER_SHA and impl["original_CP22_archive_SHA256"] == cp25.READBACK_SHA
         and summary["planned_updates"] == cp25.PLANNED and summary["steps"] == list(cp25.STEPS)
         and summary["nominal_steps"] == 25 and summary["domain_effect_verified"] is False,
         "EXACT_SEALED_CP25_SCIENCE_AND_PROVENANCE")
    for name in ("guest.py", "promotion.py", "pair.py", "cp22_ancestry.py"):
        need(pinned(root / "src" / name, 64 << 10)[1][1] == impl[name], "EXACT_RUNTIME_IMPLEMENTATION")
    source = FRAMEWORK / "generation/src"
    expected = source / "gencuda/hunyuanvideo_resume_checkpoint.py"
    need(pinned(expected, 128 << 10)[1][1] == PROVIDER_SHA, "EXACT_ORIGINAL_T09_NATIVE_PROVIDER")
    sys.path.insert(0, str(source))
    import torch

    def deny(*_args, **_kwargs):
        raise PermissionError("NO_GPU_STATE_IN_CP25_CPU_READER")

    need(not torch.cuda.is_initialized(), "EXACT_ZERO_GPU_INIT_BEFORE_NATIVE_PROVIDER")
    torch.cuda._lazy_init = torch.cuda.set_rng_state_all = torch.cuda.set_rng_state = deny
    from gencuda import hunyuanvideo_resume_checkpoint as provider
    need(Path(provider.__file__) == expected, "EXACT_RUNTIME_IMPORTED_PROVIDER")
    original = provider.load_checkpoint(CP20)
    base = original["metadata"]["contract"]
    cp25.integrity(provider, original, base, 20)
    prior, ancestry = cp25.source_proofs(root / "src/cp22-readback-6439.json")
    arms = inspect(provider, torch, base, prior, ancestry, summary, folder)
    pinned(CP20, CP20_PIN[0], CP20_PIN)
    need(not torch.cuda.is_initialized(), "NO_DEVICE_INITIALIZATION")
    return dict(request=request, actual_zero_GRES_step=step, native_GPU_step=gpu[0],
                independently_reopened_CP25_files=2, optimizer_updates_here=0, historical_native_updates=cp25.PLANNED,
                arms=arms, ending_adapter_distance=summary["ending_adapter_distance"],
                device_restore_verified=False, domain_effect_verified=False, passed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--terminal-sha", required=True)
    print(json.dumps(main(parser.parse_args()), sort_keys=True, allow_nan=False))
