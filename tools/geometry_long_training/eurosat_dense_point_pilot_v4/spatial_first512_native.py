"""Train the approved fresh RGB EuroSAT spatial model for exactly 512 updates."""

from argparse import ArgumentParser
from datetime import timedelta
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np

import data_view as inputs
import dense


HORIZON = 1536
GLOBAL_BATCH = 64
SEED = 38167
LR = 0.0003
LAYOUTS = {8: 1, 16: 2}
ARMS = ("point", "spatial")


class Patches(dense.DensePatches):
    def __getitem__(self, index):
        seed, target, mask, coords = super().__getitem__(index)
        return seed, np.where(mask, target, np.float32(0)), mask, coords


def view_data(control, view, receipt_sha):
    receipt = inputs.read(inputs.pin(view / "receipt.json", receipt_sha))
    if (receipt["schema"] != inputs.PREPARED_SCHEMA or receipt["counts"] != inputs.OFFICIAL
            or receipt["source_receipt_sha256"] != inputs.RELEASE_SHA or not receipt["supervised_media_only"]
            or receipt["blind_prompt_files_opened"] is not False or receipt["blind_targets_opened"] is not False):
        raise ValueError("Original supervised view does not match the frozen release")
    if any((view / name).exists() for name in ("test.jsonl", "gold.private.jsonl", "original_multispectral", "native")):
        raise ValueError("The actual training view includes excluded input files")
    coeff = inputs.read(inputs.pin(view / "ridge.json", receipt["ridge_sha256"]))
    matrix = np.asarray(coeff["coefficients"], dtype=np.float32)
    if matrix.shape != (3, 10) or not np.isfinite(matrix).all() or coeff["train_rows"] != inputs.CONTROL_TRAIN_ROWS:
        raise ValueError("Original RGB-only control was not carried forward")
    groups = control.load_rows(view, receipt)
    return receipt, groups, matrix


SPATIAL_FIRST512 = "results/eurosat-geo-d02-spatial-formal512-v1/continuous"
SPATIAL_USE_SHA = "4df75492d56f791695d295039fae640244c6b24ac1d59ed484ddbd8b4385e3ac"
SPATIAL_QUALIFICATION = "results/eurosat-geo-d02-spatial-pilot-v1/continuous/independent-cp2-verify.json"
SPATIAL_QUALIFICATION_SHA = "cd0430d38d93e5fbaf48dfd5edaeaa505ba9a734b1d18879f1229f511a471add"


def use_decision(args, receipt):
    approval = inputs.read(inputs.pin(args.use, SPATIAL_USE_SHA))
    frozen = {"receipt_sha256":inputs.RELEASE_SHA,"manifest_sha256":receipt["source_train_manifest_sha256"],
              "view_receipt_sha256":args.view_sha}
    dose = {"devices":8,"effective_batch":GLOBAL_BATCH,"optimizer_updates":512,
            "sample_presentations":512*GLOBAL_BATCH,"scheduler_horizon":HORIZON}
    initial = {"checkpoint_updates":[256,512],"continue_only_from_verified_cp512":False,"fresh_seed":SEED,
               "optimizer_updates":512,"sample_presentations":512*GLOBAL_BATCH}
    proof_path = args.project / SPATIAL_QUALIFICATION
    expected = {"schema":"codebench.eurosat-rgb-spatial-formal512-use/v1","decision":"authorized_for_requested_dose",
                "arm":"spatial","arms":["spatial"],"dose":dose,"initial_stage":initial,"frozen_training":frozen,
                "formal_training_authorized":True,"internal_research_requested_dose_authorized":True,
                "internal_research_full_dose_authorized":False,"blind_inputs_authorized":False,
                "checkpoint_replay_authorized":False,"dispatch_authorized_by_this_receipt":False,
                "output_slots":{"continuous":SPATIAL_FIRST512},
                "native_qualification":{"independent_read_step":"1103606.7816","original_step":"1103606.7812",
                                        "path":str(proof_path),"sha256":SPATIAL_QUALIFICATION_SHA,"trainable_parameters":4451}}
    if (args.use_sha != SPATIAL_USE_SHA or args.arm != "spatial" or args.world != 8 or args.stop != 512
            or args.checkpoint_interval != 256 or args.workers != 0 or args.output != args.project / SPATIAL_FIRST512
            or args.resume is not None or args.resume_sha is not None or args.bounded_pilot
            or any(approval.get(k) != v for k,v in expected.items())):
        raise ValueError("Only the fresh original spatial 512-update dose and unique output are approved")
    proof = inputs.read(inputs.pin(proof_path, SPATIAL_QUALIFICATION_SHA))
    if (proof["independent_cp2_step"] != "1103606.7816" or proof["original_step"] != "1103606.7812"
            or proof["arm"] != "spatial" or proof["updates"] != 2 or proof["actual_row_exposures"] != 128
            or proof["optimizer_states"] != 12 or proof["rank_rng_records"] != 8):
        raise ValueError("The exact independent spatial CP2 qualification is required")
    return SPATIAL_USE_SHA


def geometry(torch, world):
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    if (world not in LAYOUTS or int(os.environ["WORLD_SIZE"]) != world or not 0 <= rank < world
            or not 0 <= local < 8 or int(os.environ["LOCAL_WORLD_SIZE"]) != 8
            or int(os.environ["SLURM_STEP_NUM_NODES"]) != LAYOUTS[world] or not os.environ["SLURM_STEP_ID"].isdecimal()
            or torch.cuda.device_count() != 8 or torch.version.hip != "6.3.26113" or torch.version.cuda):
        raise ValueError("Expected a real one/two-node eight-DCU-per-node DTK runtime")
    device = torch.device(f"cuda:{local}")
    torch.cuda.set_device(local)
    torch.distributed.init_process_group("nccl", timeout=timedelta(minutes=10), device_id=device)
    return rank, local, device


def finite_and_mean(torch, loss):
    witness = torch.stack((torch.isfinite(loss).float(), loss.detach()))
    torch.distributed.all_reduce(witness)
    count, loss_sum = witness.cpu().tolist()
    return int(count), loss_sum / torch.distributed.get_world_size()


def save_checkpoint(torch, out, net, optimizer, schedule, contract, step, epoch, offset, length, rng, metrics, peaks):
    name = f"cp{step:05d}"
    cp = out / (name + ".pt")
    with cp.with_suffix(".partial").open("xb") as stream:
        torch.save(dict(contract=contract, step=step, epoch=epoch, offset=offset, updates_per_epoch=length,
                        model=net.state_dict(), optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                        rank_rng=rng), stream)
    cp.with_suffix(".partial").rename(cp)
    doc = {"step": step, "checkpoint": cp.name, "checkpoint_sha256": inputs.sha(cp),
           "dcu_peak_allocated_bytes_max_rank": peaks[0], "dcu_peak_reserved_bytes_max_rank": peaks[1],
           "dcu_peak_scope": "training window before checkpoint evaluation", "development": metrics}
    dense.write_json(out / (name + ".json"), doc)
    return doc


def train(args, control):
    import torch
    from torch.utils.data import DataLoader, DistributedSampler

    if not (0 < args.stop <= HORIZON and args.checkpoint_interval > 0 and args.workers >= 0):
        raise ValueError("Invalid stop, workers or checkpoint schedule")
    if bool(args.resume) != bool(args.resume_sha) or args.output.exists():
        raise ValueError("Use one unused attempt output and an exact original SHA for resume")
    receipt, groups, ridge = view_data(control, args.view, args.view_sha)
    originating_use = use_decision(args, receipt)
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
    contract["use_class"] = "spatial_first512_only"
    start_step = 0
    step, first_time, final = start_step, monotonic(), None
    try:
        if rank == 0:
            dense.write_json(args.output / "intent.json", {"contract": contract, "resume_sha256": args.resume_sha,
                             "from_step": start_step, "planned_stop": args.stop, "blind_targets_opened": False,
                             "execution_use_sha256": args.use_sha})
        for epoch in range((args.stop - 1) // len(loader) + 1):
            sampler.set_epoch(epoch)
            wrapped.train()
            before_data = monotonic()
            for offset, (features, target, mask, _) in enumerate(loader, 1):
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
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("mode", choices=["train"])
    for name in ("output", "view", "use"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("view-sha", "use-sha"):
        parser.add_argument("--"+name, required=True)
    for name in ("world", "stop", "checkpoint-interval", "workers"):
        parser.add_argument("--"+name, type=int, required=True)
    parser.add_argument("--arm", choices=["spatial"], required=True)
    args = parser.parse_args()
    args.project = args.project.resolve(strict=True)
    args.output = args.output.resolve()
    args.resume, args.resume_sha, args.bounded_pilot = None, None, False
    if args.output == args.project or not args.output.is_relative_to(args.project) or not args.output.parent.is_dir():
        raise ValueError("Output must be on common project storage with a known parent")
    train(args, inputs.load_control(args.control))


if __name__ == "__main__":
    main()
