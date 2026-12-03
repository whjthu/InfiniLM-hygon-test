"""Execute an eight-rank arm of the frozen 1,250-update Whisper comparison."""

from argparse import ArgumentParser
from contextlib import nullcontext
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from audio_release_preflight import checksum, pinned, under
from whisper_audio_ddp8 import at, device_identity, encode_pinned, gather, load_model, save, step_identity, verify_model_files
from whisper_audio_update import parameters_sha, write
from whisper_matched_sampler import ARMS, BATCH, EXPOSURES, UPDATES, positions, read_pair, read_training


WORLD = 8
COUNTERS = ("frames", "lexical_tokens", "supervised_tokens", "exposures")
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL"}


def preceding_terminal(path, pin, expected_step):
    if path is None or pin is None:
        raise ValueError("Reconcile the previous numbered Slurm step before restarting")
    rows = at(pinned(path, pin))["accounting"]
    matches = [row.split("|") for row in rows if row.startswith(expected_step + "|")]
    if len(matches) != 1 or len(matches[0]) < 3 or matches[0][1].split()[0].rstrip("+") not in TERMINAL:
        raise ValueError("Missing unambiguous original terminal accounting")


def latest_checkpoint(run):
    sealed = []
    for path in run.glob("checkpoint-*"):
        if path.is_dir() and (path / "progress.json").is_file():
            suffix = path.name.removeprefix("checkpoint-")
            if not suffix.isdecimal() or not 0 < int(suffix) <= UPDATES:
                raise ValueError("Unexpected checkpoint name")
            sealed.append((int(suffix), path))
    return max(sealed, default=(0, None))


def setup_attempt(args, run, spec_sha, dose, spec, step, cards):
    history = run / "attempts"
    history.mkdir(exist_ok=True)
    old = sorted((path for path in history.iterdir() if path.is_dir()),
                 key=lambda path: int(path.name.rsplit(".", 1)[-1]))
    begin, checkpoint = latest_checkpoint(run)
    if old:
        previous = at(old[-1] / "intent.json")
        preceding_terminal(args.previous_accounting, args.previous_accounting_sha256, previous["step"])
        if previous["step"] == step or previous["plan_sha256"] != spec_sha or previous["arm"] != args.arm:
            raise ValueError("Original attempt, arm or plan differs")
        if previous["dose_receipt_sha256"] != args.dose_receipt_sha256:
            raise ValueError("Original attempt used another frozen dose receipt")
    elif checkpoint is not None or args.previous_accounting is not None:
        raise ValueError("No original attempt owns this checkpoint or accounting record")
    if checkpoint is not None:
        if not args.resume_sha256:
            raise ValueError("Bind the latest durable progress receipt before restarting")
        pinned(checkpoint / "progress.json", args.resume_sha256)
    elif args.resume_sha256 is not None:
        raise ValueError("Resume pin supplied without a complete checkpoint")
    if not begin < args.stop_at <= UPDATES:
        raise ValueError("Stop must extend the verified optimizer cursor within the same 1250-step horizon")
    intent = {"step": step, "arm": args.arm, "start": begin, "stop": args.stop_at, "updates": UPDATES,
              "plan_sha256": spec_sha, "dose_receipt_sha256": args.dose_receipt_sha256,
              "sampler_sha256": dose["sampler_sha256"][args.arm], "slurm_gpu_ids": cards,
              "resume_sha256": args.resume_sha256, "checkpoint_interval": spec["checkpoint_interval"]}
    target = history / step
    target.mkdir()
    write(target / "intent.json", intent)
    return target


def validate_progress(progress, intent):
    if (progress["arm"] != intent["arm"] or progress["step"] != intent["start"] or
            progress["next_occurrence"] != intent["start"] * BATCH or progress["accumulation_position"] != 0 or
            any(progress[name] != intent[name] for name in
                ("plan_sha256", "dose_receipt_sha256", "sampler_sha256"))):
        raise ValueError("Checkpoint belongs to a different arm, plan, dosage or cursor")


def restore_rank(torch, run, intent, topology, optimizer, scheduler, rank):
    checkpoint = run / f"checkpoint-{intent['start']:04d}"
    progress = at(pinned(checkpoint / "progress.json", intent["resume_sha256"]))
    validate_progress(progress, intent)
    receipt = at(pinned(checkpoint / "receipt.json", progress["checkpoint_receipt_sha256"]))
    if (receipt["step"] != intent["start"] or receipt["next_occurrence"] != progress["next_occurrence"] or
            receipt["plan_sha256"] != intent["plan_sha256"] or
            receipt["lock_sha256"] != intent["sampler_sha256"] or receipt["accumulation_position"] != 0 or
            receipt["topology"] != topology):
        raise ValueError("Checkpoint members or actual rank-to-PCI topology differ")
    binding = receipt["ranks"][rank]
    if binding["rank"] != rank or binding["pid"] == os.getpid():
        raise ValueError("Original checkpoint rank or new process identity differs")
    state = torch.load(pinned(checkpoint / f"rank-{rank}.pt", binding["state_sha256"]),
                       map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["device_rng"])
    if scheduler.last_epoch != intent["start"] or scheduler.T_max != UPDATES or len(optimizer.state) != 160 or any(
            int(item["step"]) != intent["start"] for item in optimizer.state.values()):
        raise ValueError("Restored optimizer age or cosine horizon differs")
    return progress["dose"], binding


def train_step(torch, dist, project, processor, wrapped, ddp, optimizer, scheduler,
               parameters, sampler, assets, labels, index, rank):
    started = time.monotonic()
    encoded, records = [], []
    starts = wrapped.get_base_model().config.decoder_start_token_id
    limit = wrapped.get_base_model().config.max_target_positions
    for offset in positions(index, rank):
        item = sampler[offset]
        key = item["id"]
        source, sample = assets[key], labels[key]
        features, target, observed = encode_pinned(project, processor, source, sample)
        lexical = len(processor.tokenizer(sample["messages"][1]["content"],
                                          add_special_tokens=False, truncation=False)["input_ids"])
        if (lexical != item["lexical_tokens"] or observed["frames"] != item["frames"] or
                observed["pcm_sha256"] != item["pcm_sha256"] or target[0, 0].item() != starts or
                not 0 < observed["supervised_tokens"] <= limit or not torch.isfinite(features).all()):
            raise ValueError("Decoded input failed the r2 effective dose or native prefix contract")
        encoded.append((features, target))
        records.append({"index": offset, "repeat": item["repeat"], **observed, "lexical_tokens": lexical})
    gathered = gather(dist, records)
    all_rows = [row for micro in zip(*gathered, strict=True) for row in micro]
    if [row["index"] for row in all_rows] != list(range(index * BATCH, (index + 1) * BATCH)):
        raise ValueError("A rank omitted or repeated a scheduled occurrence")
    for row, expected in zip(all_rows, sampler[index * BATCH:(index + 1) * BATCH], strict=True):
        if (row["sample_id_sha256"] != sha256(expected["id"].encode()).hexdigest() or
                any(row[key] != expected[key] for key in ("repeat", "frames", "pcm_sha256", "lexical_tokens"))):
            raise ValueError("The rank batch did not gather the exact named sampler rows")
    dose = {name: sum(row[name] for row in all_rows) for name in COUNTERS if name != "exposures"}
    dose["exposures"] = len(all_rows)
    rate = optimizer.param_groups[0]["lr"]
    optimizer.zero_grad(set_to_none=True)
    summed = torch.zeros((), device="cuda", dtype=torch.float32)
    for micro, (features, target) in enumerate(encoded):
        target = target[:, 1:].cuda()
        decoder = torch.cat((target.new_full((1, 1), starts), target[:, :-1]), dim=1)
        features = features.to(device="cuda", dtype=torch.bfloat16)
        with ddp.no_sync() if micro == 0 else nullcontext():
            logits = ddp(input_features=features, decoder_input_ids=decoder, use_cache=False).logits.float()
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="sum")
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite native token loss")
            (loss * (WORLD / dose["supervised_tokens"])).backward()
        summed += loss.detach()
    if any(p.grad is None for p in parameters):
        raise ValueError("An adapter gradient is missing")
    norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
    if not norm > 0:
        raise ValueError("Zero gradient on the synchronized update")
    optimizer.step()
    scheduler.step()
    dist.all_reduce(summed)
    slowest = torch.tensor(time.monotonic() - started, device="cuda", dtype=torch.float32)
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
    return {"global_step": index + 1, "loss": float(summed) / dose["supervised_tokens"], "learning_rate": rate,
            "gradient_norm": norm, "dose": dose, "occurrences": all_rows, "max_rank_seconds": slowest.item()}


def publish_checkpoint(torch, dist, run, intent, topology, step, wrapped, adapter, frozen, frozen_pin,
                       optimizer, scheduler, totals, rank, metrics):
    if parameters_sha(frozen) != frozen_pin:
        raise ValueError("The frozen Whisper base changed")
    target = run / f"checkpoint-{step:04d}"
    temporary = run / f".pending-{step:04d}-{intent['step']}"
    save(torch, dist, temporary, intent["plan_sha256"], intent["sampler_sha256"], topology,
         step, wrapped, adapter, frozen_pin, optimizer, scheduler, rank)
    if rank == 0:
        os.fsync(metrics.fileno())
        progress = {"arm": intent["arm"], "step": step, "slurm_step": intent["step"], "next_occurrence": step * BATCH,
                    "accumulation_position": 0, "dose": totals,
                    "checkpoint_receipt_sha256": checksum(temporary / "receipt.json"),
                    "plan_sha256": intent["plan_sha256"], "sampler_sha256": intent["sampler_sha256"],
                    "dose_receipt_sha256": intent["dose_receipt_sha256"]}
        write(temporary / "progress.json", progress)
        if target.exists():
            raise FileExistsError("Refusing to overwrite a sealed formal checkpoint")
        temporary.rename(target)
    dist.barrier()
    return target


def train_rank(args, spec, spec_sha, dose, sampler, entries, run, attempt):
    import torch
    import torch.distributed as dist

    intent = at(attempt / "intent.json")
    step, cards = step_identity(spec["placements"][args.arm])
    rank = int(os.environ["RANK"])
    if (int(os.environ["WORLD_SIZE"]) != WORLD or torch.version.hip != spec["hip"] or
            intent["step"] != step or intent["slurm_gpu_ids"] != cards or intent["plan_sha256"] != spec_sha or
            intent["dose_receipt_sha256"] != args.dose_receipt_sha256 or
            intent["sampler_sha256"] != dose["sampler_sha256"][args.arm] or intent["arm"] != args.arm):
        raise ValueError("Worker does not belong to the frozen arm and current eight-card allocation")
    local = device_identity(torch, rank, spec["placements"][args.arm]["node"])
    random.seed(spec["seed"])
    torch.manual_seed(spec["seed"])
    dist.init_process_group("nccl", timeout=timedelta(seconds=300))
    try:
        topology = gather(dist, local)
        if len({row["pci"] for row in topology}) != WORLD:
            raise ValueError("Duplicated physical DCU owner")
        check = torch.tensor(rank + 1, device="cuda", dtype=torch.int32)
        dist.all_reduce(check)
        if check.item() != 36:
            raise ValueError("Eight-rank collective did not close")
        if rank == 0:
            verify_model_files(spec)
        dist.barrier()
        start = intent["start"]
        resume = run / f"checkpoint-{start:04d}" if start else None
        if resume is not None:
            progress = at(pinned(resume / "progress.json", intent["resume_sha256"]))
            validate_progress(progress, intent)
            md = at(pinned(resume / "receipt.json", progress["checkpoint_receipt_sha256"]))
            for name, pin in md["adapter_files"].items():
                pinned(resume / "adapter" / name, pin)
        processor, wrapped, ddp, adapter, frozen = load_model(spec, Path(spec["model_root"]),
                                                             resume / "adapter" if resume is not None else None)
        assets, labels = read_training(args.project, spec, args.arm, entries)
        params = [value for _, value in adapter]
        optimizer = torch.optim.AdamW(params, lr=spec["learning_rate"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=UPDATES)
        frozen_pin, initial = parameters_sha(frozen), parameters_sha(adapter)
        totals = dict.fromkeys(COUNTERS, 0)
        if resume is not None:
            totals, binding = restore_rank(torch, run, intent, topology, optimizer, scheduler, rank)
            if frozen_pin != binding["frozen_sha256"] or initial != binding["adapter_sha256"]:
                raise ValueError("Restored adapter or base weights differ")
            prefix = sampler[:start * BATCH]
            if (totals["exposures"] != len(prefix) or any(
                    totals[key] != sum(row[key] for row in prefix) for key in ("frames", "lexical_tokens"))):
                raise ValueError("Restored accumulated dose differs from the frozen sampler prefix")
        if rank == 0:
            write(attempt / "native.json", {"topology": topology, "start_step": start, "step": step,
                                            "adapter_initial_sha256": initial, "frozen_sha256": frozen_pin})
        metrics = (attempt / "loss.jsonl").open("x", encoding="utf-8", newline="\n") if rank == 0 else None
        previous_adapter = initial
        try:
            for index in range(start, intent["stop"]):
                row = train_step(torch, dist, args.project, processor, wrapped, ddp, optimizer, scheduler,
                                 params, sampler, assets, labels, index, rank)
                for key in COUNTERS:
                    totals[key] += row["dose"][key]
                end = index + 1
                if rank == 0:
                    row["cumulative"] = totals
                    print(json.dumps(row, allow_nan=False), file=metrics, flush=True)
                if end % intent["checkpoint_interval"] == 0 or end == intent["stop"]:
                    current = parameters_sha(adapter)
                    if current == previous_adapter:
                        raise ValueError("The checkpoint interval did not change the adapter")
                    target = publish_checkpoint(torch, dist, run, intent, topology, end, wrapped, adapter, frozen,
                                                frozen_pin, optimizer, scheduler, totals, rank, metrics)
                    previous_adapter = current
        finally:
            if metrics is not None:
                metrics.close()
        if rank == 0:
            if parameters_sha(adapter) == initial:
                raise ValueError("The segment did not change the adapter")
            write(attempt / "result.json", {"step": step, "global_step": end, "target_updates": UPDATES,
                                          "sample_exposures": totals["exposures"], "dose": totals,
                                          "checkpoint": target.name, "progress_sha256": checksum(target / "progress.json"),
                                          "loss_sha256": checksum(attempt / "loss.jsonl"), "terminal_accounting_verified": False})
    finally:
        dist.destroy_process_group()


def pipeline(args, spec, spec_sha, dose, run):
    import fcntl

    step, cards = step_identity(spec["placements"][args.arm])
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempt = setup_attempt(args, run, spec_sha, dose, spec, step, cards)
        argv = [sys.executable, "-B", "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc-per-node=8",
                __file__, "rank", str(args.project), str(args.plan), "--plan-sha256", spec_sha,
                "--dose-receipt-sha256", args.dose_receipt_sha256, "--arm", args.arm, "--attempt", str(attempt)]
        subprocess.run(argv, check=True)
        result = at(attempt / "result.json")
        checkpoint = run / result["checkpoint"]
        if result["global_step"] == UPDATES:
            totals = dose["arms"][args.arm]
            if (result["sample_exposures"], result["dose"]["frames"], result["dose"]["lexical_tokens"]) != (
                EXPOSURES, totals["frames"], totals["lexical_tokens"]
            ):
                raise ValueError("The actual full training dose differs from its declared target")
            root, doc = spec["releases"][args.arm]["path"], spec["holdouts"]
            write(run / "evaluation-handoff.json", {
                "arm": args.arm, "global_step": UPDATES, "step": step, "plan_sha256": spec_sha,
                "dose_receipt_sha256": args.dose_receipt_sha256,
                "checkpoint": checkpoint.relative_to(args.project).as_posix(),
                "progress_sha256": result["progress_sha256"], "release": root,
                "release_sha256": spec["releases"][args.arm]["sha256"],
                "dev_inputs_sha256": doc["dev.jsonl"], "blind_inputs_sha256": doc["test.jsonl"],
                "terminal_accounting_verified": False, "predictions_emitted": False})


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("verify-dose", "pipeline", "rank"))
    p.add_argument("project", type=Path)
    p.add_argument("plan", type=Path)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--dose-receipt-sha256", required=True)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--stop-at", type=int, default=UPDATES)
    p.add_argument("--attempt", type=Path)
    p.add_argument("--resume-sha256")
    p.add_argument("--previous-accounting", type=Path)
    p.add_argument("--previous-accounting-sha256")
    args = p.parse_args()
    args.project = args.project.resolve(strict=True)
    spec = at(pinned(under(args.project, args.plan), args.plan_sha256))
    dose, arms = read_pair(args.project, spec, args.dose_receipt_sha256)
    if args.phase == "verify-dose":
        print(json.dumps({"sampler_sha256": dose["sampler_sha256"], "matched_dose": dose["arms"]}, allow_nan=False))
        return
    if args.arm is None:
        p.error("Select one named arm for the dedicated eight-card attempt")
    run = (args.project / spec["output_root"] / args.arm).resolve()
    if not run.is_relative_to(args.project) or run == args.project:
        raise ValueError("Formal output must be inside the shared project")
    if args.phase == "pipeline":
        return pipeline(args, spec, args.plan_sha256, dose, run)
    step, _ = step_identity(spec["placements"][args.arm])
    attempt = run / "attempts" / step
    if args.attempt is None or args.attempt.resolve(strict=True) != attempt:
        raise ValueError("Rank must use its own numbered attempt directory")
    sampler, entries, _ = arms[args.arm]
    return train_rank(args, spec, args.plan_sha256, dose, sampler, entries, run, attempt)


if __name__ == "__main__":
    main()
