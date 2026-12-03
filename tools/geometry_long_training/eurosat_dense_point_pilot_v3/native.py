"""Native EuroSAT dose, restart and independent RGB-only full-resolution scoring."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import re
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
PILOT_USE = "codebench.eurosat-rgb-point-two-update-use/v1"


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


def use_decision(args, receipt):
    approval = inputs.read(inputs.pin(args.use, args.use_sha))
    expected = dict(receipt_sha256=inputs.RELEASE_SHA, manifest_sha256=receipt["source_train_manifest_sha256"])
    if getattr(args, "bounded_pilot", False):
        return narrow_use(args, approval, expected)
    dose = dict(devices=args.world, optimizer_updates=HORIZON, effective_batch=GLOBAL_BATCH,
                sample_presentations=HORIZON * GLOBAL_BATCH)
    if (approval.get("decision") != "authorized_for_requested_dose"
            or not (approval.get("formal_training_authorized") or approval.get("internal_research_full_dose_authorized"))
            or any(approval["frozen_training"].get(key) != required for key, required in expected.items())
            or any(approval["dose"].get(key) != required for key, required in dose.items())
            or args.arm not in approval.get("arms", [approval.get("arm")])):
        raise ValueError("The actual study dose, arm and layout must stay inside the approved use")
    return args.use_sha


def narrow_use(args, approval, frozen):
    dose = {"devices": 8, "scheduler_horizon": HORIZON, "effective_batch": GLOBAL_BATCH, "fresh_updates": 2,
            "fresh_image_presentations": 128}
    decision = approval.get("decision")
    replay_only = decision == "authorized_for_bounded_point_replay"
    if (approval.get("schema") != PILOT_USE or decision not in ("authorized_for_bounded_point_trial",
            "authorized_for_bounded_point_replay") or (replay_only and not args.resume)
            or approval.get("formal_training_authorized") is not False or approval.get("blind_inputs_authorized") is not False
            or approval.get("arm") != "point" or approval.get("dose") != dose
            or approval.get("frozen_training") != {**frozen, "view_receipt_sha256": args.view_sha}
            or args.arm != "point" or args.stop != 2 or args.world != 8 or args.checkpoint_interval != 1):
        raise ValueError("The approved narrow scope requires an eight-card point-only CP1/CP2 probe")
    ids = approval["output_slots"]
    if set(ids) not in ({"continuous"}, {"continuous", "replay"}) or len(set(ids.values())) != len(ids):
        raise ValueError("Each approved pilot slot must have a unique output")
    folders = {}
    for key, value in ids.items():
        name = Path(value)
        path = (args.project / name).resolve()
        if name.is_absolute() or path == args.project or not path.is_relative_to(args.project / "results"):
            raise ValueError("A pilot output slot must live in the project results directory")
        folders[key] = path
    phase = "replay" if args.resume else "continuous"
    if args.output.resolve() != folders.get(phase):
        raise ValueError("Output lies outside the single authorized trial slot")
    original_use = args.use_sha
    if args.resume:
        if approval.get("replay") != {"updates": 1, "image_presentations": 64}:
            raise ValueError("The fresh two-update approval did not grant the independent replay")
        if replay_only:
            original_use = approval["origin_use_sha256"]
            if approval["origin_checkpoint_sha256"] != args.resume_sha:
                raise ValueError("This replay is only valid for the separately named original checkpoint")
        previous = folders["continuous"]
        if args.resume.resolve(strict=True) != previous / "cp00001.pt":
            raise ValueError("The only permitted replay starts at the original pilot CP1")
        terminal = inputs.read(previous / "terminal.json")
        first = inputs.read(previous / "cp00001.json")
        if (terminal["first_update"] != 1 or terminal["last_update"] != 2
                or terminal["formal_full_dose"] is not False or terminal["contract"]["use_sha256"] != original_use
                or first["step"] != 1 or first["checkpoint_sha256"] != args.resume_sha):
            raise ValueError("The first authorized attempt did not close at CP2 with the exact resumable CP1")
    return original_use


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


def checkpoint(torch, path, pin):
    inputs.pin(path, pin)
    return torch.load(path, map_location="cpu", weights_only=True)


def restore(torch, state, contract, net, optimizer, schedule, rank):
    if state["contract"] != contract or len(state["rank_rng"]) != contract["world"]:
        raise ValueError("Changing the arm, dataset, budget or topology requires a new run")
    if not 0 < state["step"] < HORIZON or state["step"] != state["epoch"] * state["updates_per_epoch"] + state["offset"]:
        raise ValueError("Saved optimizer and deterministic sample cursor do not agree")
    if state["schedule"]["last_epoch"] != state["step"] or not state["optimizer"]["state"]:
        raise ValueError("Checkpoint is missing real optimizer or schedule state")
    net.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["schedule"])
    torch.set_rng_state(state["rank_rng"][rank]["cpu"])
    torch.cuda.set_rng_state(state["rank_rng"][rank]["dcu"])
    return state["step"], state["epoch"], state["offset"]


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
    if args.bounded_pilot:
        contract["use_class"] = "point_cp1_cp2_only"
    start_step, first_epoch, first_offset = 0, 0, 0
    if args.resume:
        saved = checkpoint(torch, args.resume, args.resume_sha)
        if saved["updates_per_epoch"] != len(loader) or (args.bounded_pilot and saved["step"] != 1):
            raise ValueError("Optimizer-to-presentations schedule changed")
        start_step, first_epoch, first_offset = restore(torch, saved, contract, net, optimizer, schedule, rank)
    if start_step >= args.stop:
        raise ValueError("A restart must add actual optimizer work")
    step, first_time, final = start_step, monotonic(), None
    try:
        if rank == 0:
            dense.write_json(args.output / "intent.json", {"contract": contract, "resume_sha256": args.resume_sha,
                             "from_step": start_step, "planned_stop": args.stop, "blind_targets_opened": False,
                             "execution_use_sha256": args.use_sha})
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


def validate_state(torch, state):
    config = state["contract"]
    step = state["step"]
    if (config["release_sha256"] != inputs.RELEASE_SHA or config["horizon"] != HORIZON
            or config["global_batch"] != GLOBAL_BATCH or not 0 < step <= HORIZON
            or state["schedule"]["last_epoch"] != step or not state["optimizer"]["state"]
            or len(state["rank_rng"]) != config["world"] or config["world"] not in LAYOUTS
            or step != state["epoch"] * state["updates_per_epoch"] + state["offset"]
            or not torch.count_nonzero(state["model"]["output.weight"]).item()):
        raise ValueError("Original checkpoint lacks a real optimizer update or a coherent resume state")
    return config


def probe(args, control):
    import torch

    if torch.cuda.is_available():
        raise ValueError("Independent probe uses a zero-DCU CPU device")
    state = checkpoint(torch, args.checkpoint, args.checkpoint_sha)
    cfg = validate_state(torch, state)
    receipt, groups, ridge = view_data(control, args.view, args.view_sha)
    if cfg["view_sha256"] != args.view_sha or cfg["ridge_sha256"] != receipt["ridge_sha256"]:
        raise ValueError("Checkpoint does not bind to this exact supervised view")
    model = dense.model(torch, cfg["arm"], ridge)
    model.load_state_dict(state["model"])
    subset = defaultdict(list)
    for block, row, digest in list(control.patches(groups["dev"]))[:16]:
        subset[block].append((row, digest))
    scored = dense.evaluate(torch, torch.device("cpu"), Patches(control, args.view, args.project, subset),
                            [(cfg["arm"], model)], 8)
    dense.write_json(args.output, {"arm": cfg["arm"], "step": state["step"], "horizon": cfg["horizon"],
                                  "rank_rng_records": len(state["rank_rng"]), "checkpoint_sha256": args.checkpoint_sha,
                                  "baseline_view_sha256": args.view_sha, "development": scored, "blind_targets_opened": False})


def compare_objects(torch, left, right, path=""):
    if isinstance(left, torch.Tensor):
        reduction = left.is_floating_point() and "rank_rng" not in path
        torch.testing.assert_close(left, right, rtol=1e-5 if reduction else 0, atol=1e-7 if reduction else 0)
    elif isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys():
        for key in left:
            compare_objects(torch, left[key], right[key], path + "/" + str(key))
    elif isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)) and len(left) == len(right):
        for a, b in zip(left, right):
            compare_objects(torch, a, b, path)
    elif left != right:
        raise ValueError(f"Replay state differs: {path}")


def replay(args):
    import torch

    left = checkpoint(torch, args.continuous, args.continuous_sha)
    right = checkpoint(torch, args.resumed, args.resumed_sha)
    for state in (left, right):
        validate_state(torch, state)
    compare_objects(torch, left, right)
    dense.write_json(args.output, {"state": "CONTINUOUS_MATCHED_RESUMED", "step": left["step"],
                                  "continuous_sha256": args.continuous_sha, "resumed_sha256": args.resumed_sha,
                                  "float_rtol": 1e-5, "float_atol": 1e-7, "rank_rng_exact": True})


def fit_decision(result):
    summary = result["geographic_macro_mae"]
    point = np.asarray(summary["point"])
    spatial = np.asarray(summary["spatial"])
    diff = result["comparisons"]["spatial_minus_point"]
    relative = 1 - float(spatial.mean() / point.mean()) if point.mean() > 0 else 0.0
    return {"paired_spatial_gain": relative,
            "pass": bool(relative >= .05 and diff["mean_ci95"][1] < 0 and np.all(spatial <= point * 1.02))}


def selected_development(args):
    import subprocess

    records, shared = {}, None
    for arm in ARMS:
        matches, previous = {}, None
        candidates = getattr(args, arm + "_runs")
        if len(candidates) not in (1, 2):
            raise ValueError("Expect one full-dose attempt or at most one planned continuation")
        for folder in (item.resolve(strict=True) for item in candidates):
            if not folder.is_relative_to(args.project) or folder == args.project:
                raise ValueError("Original training attempt must stay in the shared project scope")
            terminal = inputs.read(folder / "terminal.json")
            contract = dict(terminal["contract"])
            if (contract.pop("arm") != arm or not contract.pop("use_sha256")
                    or terminal["state"] != "DOSE_WINDOW_CLOSED"):
                raise ValueError("Original training identity or attempt closure differs")
            if shared is not None and contract != shared:
                raise ValueError("Training arms do not share the exact training and evaluation conditions")
            shared = contract
            after = 0 if previous is None else previous["last_update"]
            prior = None if previous is None else previous["checkpoint"]["checkpoint_sha256"]
            if terminal["first_update"] != after + 1 or terminal["resume_sha256"] != prior:
                raise ValueError("Planned training attempts do not form a closed continuous dose")
            step = terminal["slurm"]
            if not re.fullmatch(r"[0-9]+\.[0-9]+", step):
                raise ValueError("Invalid Slurm attempt identity")
            result = subprocess.run(["sacct", "-nP", "-S", args.accounting_start, "-j", step,
                       "-o", "JobIDRaw,State,ExitCode"], capture_output=True, text=True, check=True, timeout=15)
            if [line for line in result.stdout.splitlines() if line.startswith(step + "|")] != [step + "|COMPLETED|0:0"]:
                raise ValueError("A native training attempt is not terminal-successful")
            previous = terminal
            for index in range(256, HORIZON + 1, 256):
                if not after < index <= terminal["last_update"]:
                    continue
                entry = inputs.read(folder / f"cp{index:05d}.json")
                if entry["step"] != index or entry["checkpoint"] != f"cp{index:05d}.pt":
                    raise ValueError("Checkpoint record is not the fixed development schedule")
                dev = entry["development"]
                if dev["rows"] != inputs.OFFICIAL["dev"]["rows"] or dev["blocks"] != inputs.OFFICIAL["dev"]["groups"]:
                    raise ValueError("Development check excluded original locations")
                values = dev["geographic_macro_mae"][arm]
                if len(values) != 3 or not all(math.isfinite(value) and value >= 0 for value in values):
                    raise ValueError("Development score is invalid")
                cp = inputs.pin(folder / entry["checkpoint"], entry["checkpoint_sha256"])
                matches[index] = {"checkpoint": str(cp), "sha256": entry["checkpoint_sha256"],
                                  "development_mae": values, "original_slurm": step}
        if previous["last_update"] != HORIZON or not previous["formal_full_dose"]:
            raise ValueError("Both arms must close the complete same-schedule formal training dose")
        records[arm] = matches
    common = set(records["point"]) & set(records["spatial"])
    if common != set(range(256, HORIZON + 1, 256)):
        raise ValueError("The paired sets need every preselected common checkpoint")
    selected = min(common, key=lambda key: (np.mean([records[arm][key]["development_mae"] for arm in ARMS]), key))
    return {"release_sha256": inputs.RELEASE_SHA, "blind_targets_opened": False, "same_selected_step": selected,
            "checkpoints": {arm: records[arm][selected]["sha256"] for arm in ARMS},
            "paths": {arm: records[arm][selected]["checkpoint"] for arm in ARMS}, "development_candidates": records,
            "selection_rule": "minimize the mean geographical dev MAE across both arms at one equal update; tie earliest"}


def blind(args, control):
    import torch

    states = {arm: checkpoint(torch, path, pin) for arm, path, pin
              in (("point", args.point, args.point_sha), ("spatial", args.spatial, args.spatial_sha))}
    selected = inputs.read(inputs.pin(args.selection, args.selection_sha))
    if (selected["release_sha256"] != inputs.RELEASE_SHA or selected["blind_targets_opened"] is not False
            or selected["checkpoints"] != {"point": args.point_sha, "spatial": args.spatial_sha}):
        raise ValueError("Only development-selected and separately frozen checkpoints may open blind targets")
    fixed, models = None, []
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for arm, state in states.items():
        config = dict(validate_state(torch, state))
        if config.pop("arm") != arm or not config.pop("use_sha256") or state["step"] != selected["same_selected_step"]:
            raise ValueError("Pair definition or use scope differs")
        if fixed is not None and config != fixed:
            raise ValueError("Train view, effective dose or native layout differs between arms")
        fixed = config
        ridge = state["model"]["ridge"]
        net = dense.model(torch, arm, ridge).to(device)
        net.load_state_dict(state["model"])
        models.append((arm, net))
    if not torch.equal(states["point"]["model"]["ridge"], states["spatial"]["model"]["ridge"]):
        raise ValueError("Training arms do not share the same RGB-only control fit")
    root, source = inputs.release(control, args.project)
    groups = dense.read_blind(control, root, source)
    planned = inputs.OFFICIAL["test"]["rows"]
    try:
        result = dense.evaluate(torch, device, Patches(control, root, args.project, groups), models, 8)
        if result["rows"] != planned or result["blocks"] != inputs.OFFICIAL["test"]["groups"]:
            raise ValueError("Scoring did not retain the frozen geographic denominator")
        result["advance"] = fit_decision(result)
        result.update(planned_rows=planned, indices=list(control.TARGETS),
                      selection_sha256=args.selection_sha, blind_targets_opened=True,
                      checkpoint_step={arm: state["step"] for arm, state in states.items()})
    except Exception as error:
        result = {"state": "SCORING_FAILED", "planned_rows": planned, "planned_groups": inputs.OFFICIAL["test"]["groups"],
                  "error_type": type(error).__name__, "scoring_completed": False}
        dense.write_json(args.output, result)
        raise
    dense.write_json(args.output, result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("train", "probe", "compare-replay", "freeze-selection", "blind"):
        command = modes.add_parser(mode)
        command.add_argument("--output", type=Path, required=True)
        if mode in ("train", "probe"):
            command.add_argument("--view", type=Path, required=True)
            command.add_argument("--view-sha", required=True)
        for role in {"probe": ["checkpoint"], "compare-replay": ["continuous", "resumed"],
                     "blind": ["point", "spatial", "selection"]}.get(mode, []):
            command.add_argument("--" + role, type=Path, required=True)
            command.add_argument("--" + role + "-sha", required=True)
    trainer = modes.choices["train"]
    trainer.add_argument("--arm", choices=ARMS, required=True)
    trainer.add_argument("--world", choices=LAYOUTS, type=int, required=True)
    trainer.add_argument("--stop", type=int, required=True)
    trainer.add_argument("--workers", type=int, default=0)
    trainer.add_argument("--checkpoint-interval", type=int, default=256)
    trainer.add_argument("--use", type=Path, required=True)
    trainer.add_argument("--use-sha", required=True)
    trainer.add_argument("--resume", type=Path)
    trainer.add_argument("--resume-sha")
    trainer.add_argument("--bounded-pilot", action="store_true")
    selector = modes.choices["freeze-selection"]
    for arm in ARMS:
        selector.add_argument("--" + arm + "-runs", type=Path, nargs="+", required=True)
    selector.add_argument("--accounting-start", required=True)
    args = parser.parse_args()
    args.project = args.project.resolve(strict=True)
    args.output = args.output.resolve()
    if args.output == args.project or not args.output.is_relative_to(args.project) or not args.output.parent.is_dir():
        raise ValueError("Output must be on common project storage with a known parent")
    if args.mode == "compare-replay":
        replay(args)
        return
    if args.mode == "freeze-selection":
        dense.write_json(args.output, selected_development(args))
        return
    control = inputs.load_control(args.control)
    {"train": train, "probe": probe, "blind": blind}[args.mode](args, control)


if __name__ == "__main__":
    main()
