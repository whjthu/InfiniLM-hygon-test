"""Continue the original EuroSAT point run from verified CP512 to step 1536."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from time import monotonic

import data_view as inputs
import dense
from first512_native import (GLOBAL_BATCH, HORIZON, LR, POINT_USE_SHA, SEED,
                             Patches, checkpoint, finite_and_mean, geometry, restore,
                             save_checkpoint, view_data)


ORIGINAL = "results/eurosat-geo-d02-point-formal512-v1/continuous"
CONTINUATION = "results/eurosat-geo-d02-point-continue1536-v1/continuous"
SOURCE_CHECKPOINT = "c6bd7df54ad8d807c19fd89db2826dc7b58f72fda3999375b21706cd04981cf4"
READBACK = "7e7c41292d50d7193e97ea0aed2224c22cbe0bebe3e5996c5eae00e3b1ec2bfe"
ORIGINAL_TERMINAL = "ca07f783c9805ee0165edb86cefc22f4f87f76a08252d99f7ee8d5777ca4b9d4"


def authorize(args, receipt):
    if (args.arm != "point" or args.world != 8 or args.stop != HORIZON or args.checkpoint_interval != 256
            or args.workers != 0 or args.output != args.project / CONTINUATION
            or args.resume != args.project / ORIGINAL / "cp00512.pt"
            or args.proof != args.project / ORIGINAL / "independent-first512-readback.json"
            or args.resume_sha != SOURCE_CHECKPOINT or args.proof_sha != READBACK or args.use_sha != POINT_USE_SHA):
        raise ValueError("Only the point continuation from the original independent CP512 is available in this scope")
    frozen = {"receipt_sha256": inputs.RELEASE_SHA, "manifest_sha256": receipt["source_train_manifest_sha256"],
              "view_receipt_sha256": args.view_sha}
    use = inputs.read(inputs.pin(args.use, POINT_USE_SHA))
    if (use["schema"] != "codebench.eurosat-rgb-point-full-use/v1" or use["decision"] != "authorized_for_requested_dose"
            or use["frozen_training"] != frozen or use["formal_training_authorized"] is not True
            or use["internal_research_full_dose_authorized"] is not True
            or use["blind_inputs_authorized"] is not False or use["arms"] != ["point"]
            or use["dose"] != {"devices":8,"effective_batch":64,"optimizer_updates":1536,"sample_presentations":98304,"scheduler_horizon":1536}
            or use["initial_stage"]["continue_only_from_verified_cp512"] is not True):
        raise ValueError("The original frozen data-use scope does not cover these remaining point updates")
    proved = inputs.read(inputs.pin(args.proof, READBACK))
    if (proved["training_step"] != "1103606.7792" or proved["reader_step"] != "1103606.7802"
            or proved["terminal_sha256"] != ORIGINAL_TERMINAL or proved["stage_updates"] != 512
            or proved["total_example_presentations"] != 32768 or proved["zero_dcu"] is not True
            or [row["step"] for row in proved["checkpoints"]] != [256,512]
            or proved["checkpoints"][-1]["checkpoint_sha256"] != SOURCE_CHECKPOINT
            or proved["checkpoints"][-1]["sample_cursor"] != {"epoch": 1,"epoch_updates": 262,"offset": 250}):
        raise ValueError("The independent original CP512 proof has inconsistent training identity or cursor")
    inputs.pin(args.resume, SOURCE_CHECKPOINT)
    return POINT_USE_SHA


def train(args, control):
    import torch
    from torch.utils.data import DataLoader, DistributedSampler

    if not (0 < args.stop <= HORIZON and args.checkpoint_interval > 0 and args.workers >= 0):
        raise ValueError("Invalid stop, workers or checkpoint schedule")
    if bool(args.resume) != bool(args.resume_sha) or args.output.exists():
        raise ValueError("Use one unused attempt output and an exact original SHA for resume")
    receipt, groups, ridge = view_data(control, args.view, args.view_sha)
    originating_use = authorize(args, receipt)
    rank, local, device = geometry(torch, args.world)
    torch.manual_seed(SEED)
    if rank == 0:
        args.output.mkdir(mode=0o700)
    torch.distributed.barrier()
    net = dense.model(torch, args.arm, ridge).to(device)
    wrapped = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local])
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, HORIZON, eta_min=LR / 10)
    training = Patches(control, args.view, args.project, groups["train"])
    development = Patches(control, args.view, args.project, groups["dev"])
    sampler = DistributedSampler(training, num_replicas=args.world, rank=rank, seed=SEED, drop_last=True)
    loader = DataLoader(training, batch_size=GLOBAL_BATCH // args.world, sampler=sampler, drop_last=True,
                        num_workers=args.workers,
                        generator=torch.Generator().manual_seed(SEED + rank))
    if len(loader) < 1:
        raise ValueError("Empty global update window")
    contract = {"arm": args.arm, "world": args.world, "view_sha256": args.view_sha, "release_sha256": inputs.RELEASE_SHA,
                "ridge_sha256": receipt["ridge_sha256"], "use_sha256": originating_use, "horizon": HORIZON,
                "global_batch": GLOBAL_BATCH, "seed": SEED, "learning_rate": LR, "workers_per_rank": args.workers}
    contract["use_class"] = "point_first512_only"
    saved = checkpoint(torch, args.resume, args.resume_sha)
    if saved["updates_per_epoch"] != len(loader):
        raise ValueError("Optimizer-to-presentations schedule changed")
    start_step, first_epoch, first_offset = restore(torch, saved, contract, net, optimizer, schedule, rank)
    if (start_step, first_epoch, first_offset) != (512, 1, 250):
        raise ValueError("Restored checkpoint differs from the original CP512 sample cursor")
    if start_step >= args.stop:
        raise ValueError("A restart must add actual optimizer work")
    step, first_time, final = start_step, monotonic(), None
    try:
        if rank == 0:
            dense.write_json(args.output / "intent.json", {"contract": contract, "resume_sha256": args.resume_sha,
                             "from_step": start_step, "planned_stop": args.stop, "blind_targets_opened": False,
                             "execution_use_sha256": args.use_sha, "independent_cp512_sha256": args.proof_sha})
        for epoch in range(first_epoch, (args.stop - 1) // len(loader) + 1):
            sampler.set_epoch(epoch)
            wrapped.train()
            before_data = monotonic()
            for offset, (features, target, mask, _) in enumerate(loader, 1):
                if epoch == first_epoch and offset <= first_offset:
                    before_data = monotonic()
                    continue
                when = monotonic()
                load_wait = when - before_data
                features, target, mask = (item.to(device) for item in (features, target, mask))
                optimizer.zero_grad(set_to_none=True)
                _, prediction = wrapped(features)
                loss = torch.nn.functional.smooth_l1_loss(prediction, target, reduction="none", beta=0.05)
                retained = loss.masked_fill(~mask, 0)
                loss = (retained.sum(dim=(2, 3)) / mask.sum(dim=(2, 3)).clamp_min(1)).mean()
                valid, average = finite_and_mean(torch, loss)
                if valid != args.world:
                    raise ValueError("A rank produced nonfinite loss before optimizer update")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
                step += 1
                torch.cuda.synchronize()
                elapsed = torch.tensor([monotonic() - before_data, load_wait, monotonic() - when], device=device)
                torch.distributed.all_reduce(elapsed, op=torch.distributed.ReduceOp.MAX)
                if rank == 0:
                    wall_time, input_wait, update_time = map(float, elapsed.cpu().tolist())
                    with (args.output / "loss.jsonl").open("a", encoding="utf8") as progress:
                        progress.write(json.dumps({"step": step, "mean_rank_loss": average, "grad_norm": float(norm),
                            "learning_rate": schedule.get_last_lr()[0], "max_rank_step_seconds": wall_time,
                            "max_rank_input_wait_seconds": input_wait, "max_rank_update_seconds": update_time,
                            "image_presentations": step * GLOBAL_BATCH}, allow_nan=False) + "\n")
                if step % args.checkpoint_interval == 0 or step == args.stop:
                    peaks = torch.tensor([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()], device=device)
                    torch.distributed.all_reduce(peaks, op=torch.distributed.ReduceOp.MAX)
                    rng = [None] * args.world
                    torch.distributed.all_gather_object(rng, {"cpu": torch.get_rng_state(), "dcu": torch.cuda.get_rng_state()})
                    if rank == 0:
                        train_dev_eval = step >= 256
                        metrics = dense.evaluate(torch, device, development, [(args.arm, net)], 8) if train_dev_eval else None
                        final = save_checkpoint(torch, args.output, net, optimizer, schedule, contract, step, epoch, offset,
                                                len(loader), rng, metrics, peaks.cpu().tolist())
                        net.train()
                    torch.distributed.barrier()
                    torch.cuda.reset_peak_memory_stats()
                if step == args.stop:
                    break
                before_data = monotonic()
        if rank == 0:
            dense.write_json(args.output / "terminal.json", {"state": "DOSE_WINDOW_CLOSED", "contract": contract,
                "first_update": start_step + 1, "last_update": step, "checkpoint": final, "elapsed_seconds": monotonic() - first_time,
                "formal_full_dose": step == HORIZON, "resume_sha256": args.resume_sha, "execution_use_sha256": args.use_sha,
                "slurm": os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"]})
    except Exception as error:
        if rank == 0:
            dense.write_json(args.output / "failure.json", {"state": "FAILED", "steps_planned": args.stop,
                "last_update": step, "error_type": type(error).__name__, "checkpoint": final})
        raise
    finally:
        torch.distributed.destroy_process_group()



def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "control", "output", "view", "use", "resume", "proof"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("view-sha", "use-sha", "resume-sha", "proof-sha"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    args.project = args.project.resolve(strict=True)
    args.output = args.output.resolve()
    args.arm, args.world, args.stop, args.checkpoint_interval, args.workers = "point", 8, HORIZON, 256, 0
    if not args.output.parent.is_dir() or args.output.exists() or args.output.is_symlink():
        raise ValueError("Expect the fresh exact continuation output after the original attempt")
    for name in ("view", "use", "resume", "proof", "control"):
        p = getattr(args,name)
        if not p.is_relative_to(args.project) or p.is_symlink():
            raise ValueError("Continuation inputs must stay in their exact project path")
    if args.check_only:
        receipt = inputs.read(inputs.pin(args.view/"receipt.json",args.view_sha))
        authorize(args,receipt)
        print(json.dumps({"validated":True,"before":512,"through":1536,"world":8,"batch":64,"actual_updates":0}))
    else:
        train(args, inputs.load_control(args.control))


if __name__ == "__main__":
    main()
