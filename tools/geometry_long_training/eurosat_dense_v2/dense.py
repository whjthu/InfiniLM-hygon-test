"""Fit and compare equal-budget RGB-only residual decoders on dense EuroSAT targets."""

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np


def load_control(path):
    module = importlib.util.spec_from_file_location("dense_rgb_control", path)
    control = importlib.util.module_from_spec(module)
    module.loader.exec_module(control)
    return control


def read_release(control, project, pin):
    release = project / "datasets" / "multimodal-releases" / control.VERSION
    receipt = json.loads(control.checked(release / "receipt.json", pin))
    if receipt["version_id"] != control.VERSION:
        raise ValueError("Unexpected frozen release")
    return release, receipt


def manifest(control, release, receipt, name):
    pin = receipt["outputs"][name]
    path = release / name
    if Path(pin["path"]).resolve(strict=True) != path:
        raise ValueError(f"Manifest path differs: {name}")
    return list(map(json.loads, control.checked(path, pin["sha256"], pin["bytes"]).splitlines()))


def read_blind(control, release, receipt):
    inputs = {row["id"]: row for row in manifest(control, release, receipt, "test.jsonl")}
    gold = {row["id"]: row for row in manifest(control, release, receipt, "gold.private.jsonl")}
    assets = manifest(control, release, receipt, "assets.private.jsonl")
    expected = receipt["counts"]["test"]
    if set(inputs) != set(gold) or len(inputs) != expected["rows"]:
        raise ValueError("Blind inputs and private targets differ")
    grouped = defaultdict(list)
    seen_blocks = {}
    seen_images = set()
    for asset in assets:
        split, block, image_pin = asset["split"], tuple(asset["geographic_block"]), asset["original_rgb_sha256"]
        if len(block) != 2 or seen_blocks.setdefault(block, split) != split or image_pin in seen_images:
            raise ValueError("Asset content or geographic group repeats across the release")
        seen_images.add(image_pin)
        if split != "test":
            continue
        row = inputs.pop(asset["id"])
        target = gold[asset["id"]]
        fields = ("spectral_indices", "targets_sha256", "valid_pixels")
        if set(row) != {"id", "images", "task"} or row["images"] != [asset["image"]]:
            raise ValueError("A blind input has unexpected fields or media")
        if any(target[field] != asset[field] for field in fields):
            raise ValueError("Blind gold and asset targets differ")
        grouped[block].append(({**row, **target}, image_pin))
    if inputs or len(grouped) != expected["groups"]:
        raise ValueError("Blind geographic coverage differs")
    return grouped


def load_example(control, release, project, row, image_pin):
    inputs, measurements = control.load_patch(release, row, image_pin, project)
    return (
        inputs.T.reshape(10, 64, 64).astype(np.float32),
        np.stack([values.reshape(64, 64) for values, _ in measurements]),
        np.stack([mask.reshape(64, 64) for _, mask in measurements]),
    )


class DensePatches:
    def __init__(self, control, release, project, grouped):
        self.control = control
        self.release = release
        self.project = project
        self.rows = [(block, row, digest) for block, rows in sorted(grouped.items()) for row, digest in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        block, row, digest = self.rows[index]
        return (*load_example(self.control, self.release, self.project, row, digest), np.asarray(block))


def model(torch, arm, weights):
    nn = torch.nn

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("ridge", torch.as_tensor(weights, dtype=torch.float32))
            self.input = nn.Conv2d(3, 32, 1)
            self.mix = nn.ModuleList(nn.Conv2d(32, 32, 1) for _ in range(4))
            self.output = nn.Conv2d(32, 3, 1)
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

        def forward(self, features):
            baseline = torch.einsum("oc,bchw->bohw", self.ridge, features).clamp(-1, 1)
            hidden = self.input(features[:, 1:4])
            for k, layer in enumerate(self.mix):
                update = hidden
                if arm == "spatial":
                    radius = (1, 2, 4, 8)[k]
                    update = nn.functional.avg_pool2d(hidden, 2 * radius + 1, stride=1,
                                                     padding=radius, count_include_pad=False)
                hidden = hidden + nn.functional.gelu(layer(update))
            return baseline, (baseline + self.output(hidden)).clamp(-1, 1)

    return Decoder()


def paired_metrics(blocks, keys):
    totals = np.stack([blocks[block] for block in sorted(blocks)])
    errors = totals[:, :len(keys), :] / totals[:, -1:, :]
    macro = errors.mean(axis=0)
    micro = totals[:, :len(keys), :].sum(axis=0) / totals[:, -1:, :].sum(axis=0)
    draws = np.random.default_rng(20261204).integers(len(totals), size=(4000, len(totals)))
    comparisons = {}
    for index in range(1, len(keys)):
        # The full blind evaluation compares both arms and the common RGB ridge.
        references = (0, 1) if index == 2 else (0,)
        for ref in references:
            delta = errors[:, index] - errors[:, ref]
            comparisons[f"{keys[index]}_minus_{keys[ref]}"] = dict(
                per_index_delta=delta.mean(axis=0).tolist(),
                per_index_ci95=np.quantile(delta[draws].mean(axis=1), [0.025, 0.975], axis=0).T.tolist(),
                mean_delta=float(delta.mean()),
                mean_ci95=np.quantile(delta.mean(axis=1)[draws].mean(axis=1), [0.025, 0.975]).tolist(),
            )
    return dict(blocks=len(totals), scored_pixels=totals[:, -1].sum(axis=0).astype(int).tolist(),
                geographic_macro_mae=dict(zip(keys, macro.tolist())),
                pixel_mae=dict(zip(keys, micro.tolist())), comparisons=comparisons)


def evaluate(torch, device, dataset, models, batch_size):
    names = ["rgb_ridge", *(name for name, _ in models)]
    blocks = defaultdict(lambda: np.zeros((len(names) + 1, 3), dtype=np.float64))
    for _, net in models:
        net.eval()
    iterator = torch.utils.data.DataLoader(dataset, batch_size=batch_size)
    with torch.inference_mode():
        for features, target, mask, coords in iterator:
            features, target, mask = (value.to(device) for value in (features, target, mask))
            predictions = [net(features) for _, net in models]
            errors = [
                ((prediction - target).abs() * mask).sum(dim=(2, 3)).cpu().numpy()
                for prediction in [predictions[0][0], *(tuned for _, tuned in predictions)]
            ]
            if not all(np.isfinite(values).all() for values in errors):
                raise ValueError("Nonfinite prediction on a frozen row")
            counts = mask.sum(dim=(2, 3)).cpu().numpy()
            for block, values in zip(coords.tolist(), np.stack([*errors, counts], axis=1)):
                blocks[tuple(block)] += values
    result = paired_metrics(blocks, names)
    result.update(rows=len(dataset), failures=0)
    return result


def write_json(path, document):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def preflight(args, control, release, receipt):
    grouped = control.load_rows(release, receipt)
    result = {}
    for split, groups in grouped.items():
        rows = list(control.patches(groups))[:args.rows]
        for _, row, image_pin in rows:
            load_example(control, release, args.project, row, image_pin)
        result[split] = dict(verified_assets=len(rows), released_groups=len(groups),
                             released_rows=sum(map(len, groups.values())))
    write_json(args.output, dict(version=control.VERSION, receipt_sha256=args.receipt_sha256,
                                 formal_training_authorized=receipt["formal_training_authorized"],
                                 blind_targets_opened=0, splits=result))


def load_checkpoint(torch, path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Checkpoint SHA-256 differs")
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=True)


def probe(args, control, release, receipt):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = load_checkpoint(torch, args.checkpoint, args.checkpoint_sha256)
    if state["contract"]["receipt_sha256"] != args.receipt_sha256:
        raise ValueError("Checkpoint belongs to a different frozen release")
    if (state["step"] <= 0 or not state["optimizer"]["state"]
            or state["schedule"]["last_epoch"] != state["step"]
            or not torch.count_nonzero(state["model"]["output.weight"]).item()):
        raise ValueError("Checkpoint does not show a genuine update with optimizer and schedule state")
    arm = state["contract"]["arm"]
    net = model(torch, arm, state["model"]["ridge"]).to(device)
    net.load_state_dict(state["model"])
    grouped = control.load_rows(release, receipt)["dev"]
    rows = list(control.patches(grouped))[:args.rows]
    selected = defaultdict(list)
    for block, row, digest in rows:
        selected[block].append((row, digest))
    metrics = evaluate(torch, device, DensePatches(control, release, args.project, selected), [(arm, net)], 8)
    write_json(args.output, dict(update=state["step"], arm=arm, checkpoint_sha256=args.checkpoint_sha256,
                                 blind_targets_opened=0, metrics=metrics))


def authorize(args, control, receipt, world):
    if receipt.get("formal_training_authorized") is True:
        return
    if not args.authorization or not args.authorization_sha256:
        raise ValueError("The pinned release needs its exact full-dose data-use decision")
    decision = json.loads(control.checked(args.authorization, args.authorization_sha256))
    frozen, dose = decision["frozen_training"], decision["dose"]
    if (decision.get("decision") != "authorized_for_requested_dose"
            or not (decision.get("formal_training_authorized") is True
                    or decision.get("internal_research_full_dose_authorized") is True)
            or frozen["receipt_sha256"] != args.receipt_sha256
            or frozen["manifest_sha256"] != receipt["outputs"]["train.jsonl"]["sha256"]
            or dose["devices"] != world or dose["optimizer_updates"] != args.steps
            or dose["effective_batch"] != args.batch or dose["sample_presentations"] != args.steps * args.batch):
        raise ValueError("Data-use decision does not cover the frozen training version and effective dose")


def train(args, control, release, receipt):
    import torch
    from torch.utils.data import DataLoader, DistributedSampler

    if args.steps < 1 or not 0 < args.checkpoint_interval <= args.steps:
        raise ValueError("Invalid update or checkpoint dose")
    if args.batch < 1 or args.workers < 0 or args.lr <= 0:
        raise ValueError("Invalid batch, loader worker count or learning rate")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    authorize(args, control, receipt, world)
    if world > 1:
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group("nccl")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if args.batch % world:
        raise ValueError("Global batch must divide the number of ranks")
    torch.manual_seed(args.seed)
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    if world > 1:
        torch.distributed.barrier()
    grouped = control.load_rows(release, receipt)
    if rank == 0:
        weights, _, _ = control.fit(args.project, release, control.patches(grouped["train"]))
        write_json(args.output / "ridge.json", weights.tolist())
    if world > 1:
        torch.distributed.barrier()
    weights = json.loads((args.output / "ridge.json").read_bytes())
    net = model(torch, args.arm, weights).to(device)
    forward = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local_rank]) if world > 1 else net
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=args.lr / 10)
    training = DensePatches(control, release, args.project, grouped["train"])
    development = DensePatches(control, release, args.project, grouped["dev"])
    sampler = DistributedSampler(training, num_replicas=world, rank=rank, seed=args.seed, drop_last=True)
    loader = DataLoader(training, batch_size=args.batch // world, sampler=sampler,
                        drop_last=True, num_workers=args.workers)
    if not len(loader):
        raise ValueError("Training data is smaller than the requested effective batch")
    contract = dict(arm=args.arm, steps=args.steps, seed=args.seed, batch=args.batch, lr=args.lr,
                    world=world, receipt_sha256=args.receipt_sha256,
                    authorization_sha256=args.authorization_sha256)
    step, first_epoch, first_offset, best = 0, 0, 0, float("inf")
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["contract"] != contract:
            raise ValueError("Resume checkpoint does not match the formal run")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        step, first_epoch, first_offset, best = (state[name] for name in ("step", "epoch", "offset", "best"))
        if not 0 < step < args.steps or step != first_epoch * len(loader) + first_offset:
            raise ValueError("Resume checkpoint covers an invalid or already complete dose")
    start = monotonic()
    for epoch in range(first_epoch, (args.steps - 1) // len(loader) + 1):
        sampler.set_epoch(epoch)
        forward.train()
        for offset, (features, target, mask, _) in enumerate(loader, 1):
            if epoch == first_epoch and offset <= first_offset:
                continue
            features, target, mask = (value.to(device) for value in (features, target, mask))
            optimizer.zero_grad(set_to_none=True)
            _, prediction = forward(features)
            loss = (torch.nn.functional.smooth_l1_loss(prediction, target, reduction="none", beta=0.05) * mask)
            loss = (loss.sum(dim=(2, 3)) / mask.sum(dim=(2, 3)).clamp_min(1)).mean()
            ok = torch.isfinite(loss).int()
            if world > 1:
                torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN)
            if not ok.item():
                raise ValueError("Nonfinite loss in an active rank")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            step += 1
            if rank == 0:
                print(json.dumps(dict(update=step, loss=loss.item(), sample_positions=step * args.batch,
                                      seconds=monotonic() - start)), flush=True)
            if step % args.checkpoint_interval == 0 or step == args.steps:
                if rank == 0:
                    key = f"cp{step:05d}"
                    dev = evaluate(torch, device, development, [(args.arm, net)], args.batch // world)
                    objective = float(np.mean(dev["geographic_macro_mae"][args.arm]))
                    improved = objective < best
                    best = min(best, objective)
                    tensor_path = args.output / f"{key}.pt"
                    torch.save(dict(contract=contract, step=step, epoch=epoch, offset=offset,
                                    best=best, model=net.state_dict(), optimizer=optimizer.state_dict(),
                                    schedule=schedule.state_dict()), tensor_path.with_suffix(".tmp"))
                    tensor_path.with_suffix(".tmp").rename(tensor_path)
                    write_json(args.output / f"{key}-dev.json", dict(checkpoint=tensor_path.name,
                               update=step, best_on_development=improved, metrics=dev))
                    net.train()
                if world > 1:
                    torch.distributed.barrier()
            if step == args.steps:
                break
    if rank == 0:
        write_json(args.output / "terminal.json", dict(contract=contract, update=step, best_dev=best))
    if world > 1:
        torch.distributed.destroy_process_group()


def blind(args, control, release, receipt):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, contracts, authorizations = [], [], {}
    weights = None
    for arm, checkpoint, sha in (("point", args.point, args.point_sha256),
                                 ("spatial", args.spatial, args.spatial_sha256)):
        if not sha:
            raise ValueError("Freeze both development-selected checkpoint hashes before blind scoring")
        state = load_checkpoint(torch, checkpoint, sha)
        contract = dict(state["contract"])
        if contract.pop("arm") != arm or contract["receipt_sha256"] != args.receipt_sha256:
            raise ValueError("Checkpoint arm or released training manifest differs")
        authorization = contract.pop("authorization_sha256")
        if receipt.get("formal_training_authorized") is not True and not authorization:
            raise ValueError("Checkpoint is missing the full-dose data-use decision")
        authorizations[arm] = authorization
        contracts.append(contract)
        ridge = state["model"]["ridge"]
        if weights is not None and not torch.equal(ridge, weights):
            raise ValueError("Model arms don't share the pinned RGB ridge")
        weights = ridge
        net = model(torch, arm, weights).to(device)
        net.load_state_dict(state["model"])
        models.append((arm, net))
    if contracts[0] != contracts[1]:
        raise ValueError("Arms do not match the declared budget and common inputs")
    groups = read_blind(control, release, receipt)
    result = evaluate(torch, device, DensePatches(control, release, args.project, groups), models, args.batch)
    result.update(indices=control.TARGETS, receipt_sha256=args.receipt_sha256,
                  authorization_sha256=authorizations,
                  checkpoints={"point": args.point_sha256, "spatial": args.spatial_sha256})
    write_json(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-source", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--receipt-sha256", required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("preflight", "train", "probe", "blind"):
        command = modes.add_parser(mode)
        command.add_argument("--output", type=Path, required=True)
        if mode in ("preflight", "probe"):
            command.add_argument("--rows", type=int, default=16)
        else:
            command.add_argument("--batch", type=int, default=64)
    training, scoring = modes.choices["train"], modes.choices["blind"]
    modes.choices["probe"].add_argument("--checkpoint", type=Path, required=True)
    modes.choices["probe"].add_argument("--checkpoint-sha256", required=True)
    training.add_argument("--arm", choices=("point", "spatial"), required=True)
    training.add_argument("--steps", type=int, default=1536)
    training.add_argument("--checkpoint-interval", type=int, default=256)
    training.add_argument("--lr", type=float, default=0.0003)
    training.add_argument("--seed", type=int, default=38167)
    training.add_argument("--workers", type=int, default=0)
    training.add_argument("--resume", type=Path)
    training.add_argument("--authorization", type=Path)
    training.add_argument("--authorization-sha256")
    for arm in ("point", "spatial"):
        scoring.add_argument(f"--{arm}", type=Path, required=True)
        scoring.add_argument(f"--{arm}-sha256", required=True)
    args = parser.parse_args()
    args.project = args.project.resolve(strict=True)
    control = load_control(args.baseline_source)
    release, receipt = read_release(control, args.project, args.receipt_sha256)
    if args.mode in ("preflight", "probe") and args.rows < 1:
        parser.error("Preflight must read real assets")
    globals()[args.mode](args, control, release, receipt)


if __name__ == "__main__":
    main()
