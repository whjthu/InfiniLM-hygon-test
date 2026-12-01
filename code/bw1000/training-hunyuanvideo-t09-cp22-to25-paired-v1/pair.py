"""Evidence and one-use Muon rate control for the isolated step-21 pair."""
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
LABEL = "training-hunyuanvideo-cached-native25-target-v3"
ORIGINAL = ROOT / "results" / LABEL / "outputs/hunyuanvideo-1.5/train" / LABEL
CP20 = ORIGINAL / "checkpoint-20/state.pt"
CP20_PIN = (7479771, "53f89e26678ff2853d2c8d7482ba63d80c6ec2c1a28e8f0881856e2c29ce3331")
STEPS_PIN = (6642, "81ad37d6b57c939e10a5b4891102b47f138ae0f13687aaf598a89a58d2fea73b")
CACHE_SHA = "9bdbaccaada6be6080ace96aa464f70adc8041bd43e58eae58052c5b2eab541b"
BACKEND_SHA = "2331d0fa942eb3908dc5392df6008355524f013a0fbdb5067202f9a74400ccae"
PROVIDER_SHA = "b9ed0e8ae1c815f8bb32896d51d2d69b14805fa4962a8899b8ed5f509d18eb4e"


def need(ok, code):
    if not ok:
        raise ValueError(code)


def pinned(path, limit, wanted=None):
    before = path.lstat()
    need(path.resolve(strict=True) == path and stat.S_ISREG(before.st_mode)
         and 0 < before.st_size <= limit, "EXACT_CANONICAL_T09_INPUT")
    identity = lambda x: (x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns, x.st_ctime_ns)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW), "rb") as stream:
        opened = os.fstat(stream.fileno())
        body = stream.read(limit + 1)
        closed = os.fstat(stream.fileno())
        need(os.fstatvfs(stream.fileno()).f_flag & os.ST_RDONLY, "EXACT_T09_READONLY_ORIGINAL")
    pin = (len(body), sha256(body).hexdigest())
    need(identity(before) == identity(opened) == identity(closed) == identity(path.lstat())
         and len(body) == before.st_size and (wanted is None or pin == wanted), "EXACT_STABLE_T09_INPUT_BYTES")
    return body, pin


def write(path, result):
    with path.open("x", encoding="utf-8") as out:
        json.dump(result, out, sort_keys=True, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())


def archived_step():
    raw, _ = pinned(ORIGINAL / "steps.ndjson", STEPS_PIN[0], STEPS_PIN)
    rows = [json.loads(line) for line in raw.splitlines()]
    need([row["global_step"] for row in rows] == list(range(1, 26)), "EXACT_ARCHIVED_794_STEPS")
    return {key: rows[20][key] for key in ("loss", "grad_norm")}


def apply_muon(optimizer, factor, original_rates):
    """Only the exact native call sees scaled rates; preserve all saved group fields."""
    groups = tuple(optimizer.param_groups)
    need(factor in (1.0, .5) and groups and len(groups) == len(original_rates)
         and all(type(group["lr"]) is float and group["lr"] == rate and math.isfinite(rate) and rate > 0
                 for group, rate in zip(groups, original_rates)), "EXACT_RESTORED_MUON_GROUP_RATES")
    applied = tuple(rate * factor for rate in original_rates)
    shape = tuple((tuple(map(id, group["params"])), {k: v for k, v in group.items() if k not in ("params", "lr")})
                  for group in groups)
    try:
        for group, lr in zip(groups, applied):
            group["lr"] = lr
        optimizer.step()
        need(tuple(map(id, groups)) == tuple(map(id, optimizer.param_groups)) and
             tuple(group["lr"] for group in groups) == applied and
             shape == tuple((tuple(map(id, g["params"])), {k: v for k, v in g.items() if k not in ("params", "lr")})
                            for g in groups), "EXACT_MUON_STEP_GROUP_OWNERSHIP")
    finally:
        for group, rate in zip(groups, original_rates):
            group["lr"] = rate
    return applied


def delta(before, after):
    need(set(before) == set(after), "EXACT_TRAINABLE_KEYS_AFTER_STEP21")
    squares, changed = [], 0
    for name, prior in before.items():
        current = after[name]
        need(prior.shape == current.shape and prior.dtype == current.dtype, "EXACT_TRAINABLE_SCHEMA_AFTER_STEP21")
        diff = current.double() - prior.double()
        changed += int(diff.count_nonzero())
        squares.append(float(diff.square().sum()))
    count = math.sqrt(math.fsum(squares))
    need(math.isfinite(count) and count > 0 and changed > 0, "EXACT_POSITIVE_FINITE_STEP21_DELTA")
    return dict(L2=count, changed_elements=changed, trainable_tensors=len(before))


def join(control, half, reference):
    for key in ("loss", "grad_norm"):
        need(math.isfinite(reference[key]) and (key != "grad_norm" or reference[key] > 0)
             and control[key] == half[key] == reference[key], "EXACT_ORIGINAL_AND_PAIRED_STEP21_PREUPDATE")
    need(all(control[key] == half[key] for key in ("operands_SHA256", "clipped_gradients_SHA256",
                                                   "starting_adapter_SHA256", "starting_state_SHA256",
                                                   "starting_RNG_SHA256", "ending_RNG_SHA256"))
         and control["ending_adapter_SHA256"] != half["ending_adapter_SHA256"]
         and tuple(half["applied_lr"]) == tuple(.5 * rate for rate in control["applied_lr"]),
         "EXACT_PAIRED_STEP21_ONE_FACTOR_AND_DISTINCT_RESULT")


def run_pair(checkpoint, payload, contract, model, optimizer, train_step, output, implementation):
    need(payload["metadata"]["global_optimizer_step"] == 20 and
         (contract["warmup_steps"], contract["max_steps"], contract["total_global_steps"]) == (5, 20, 25)
         and contract["data_order"] == [CACHE_SHA] and checkpoint.next_coordinate(payload["metadata"]) ==
         {"global_optimizer_step": 21, "measured_step": 16, "cache_cursor": 0},
         "EXACT_ORIGINAL_CP20_NEXT_STEP21")
    reference = archived_step()
    frozen = {name: (id(p), p._version) for name, p in model.named_parameters() if not p.requires_grad}
    original_rates = tuple(group["lr"] for group in payload["state"]["optimizer"]["param_groups"])
    output.mkdir(mode=0o700)
    write(output / "pair-intent.json", dict(planned_arms=["native_rate", "half_rate"], planned_updates=2,
                                            original_checkpoint=CP20_PIN[1], diagnostic_source=implementation))
    arms, attempted = {}, []
    for arm, factor in (("native_rate", 1.), ("half_rate", .5)):
        folder = output / arm
        folder.mkdir(mode=0o700)
        try:
            checkpoint.restore_checkpoint(payload, contract, model, optimizer)
            checkpoint.assert_restored_boundary(payload, contract, model, optimizer)
            start = payload["state"]["trainable"]
            trace = dict(factor=factor, original_rates=original_rates, arm=arm, journal=folder)
            write(folder / "intent.json", dict(step=21, factor=factor, cp20_SHA256=CP20_PIN[1]))
            attempted.append(arm)
            result = train_step(21, trace)
            need({name: (id(p), p._version) for name, p in model.named_parameters() if not p.requires_grad} == frozen,
                 "EXACT_UNCHANGED_FROZEN_PARAMETER_IDENTITIES")
            need(all(result[key] == reference[key] for key in reference), "EXACT_ORIGINAL_794_STEP21_SCALARS")
            arm_contract = deepcopy(contract)
            arm_contract["identity"]["dependencies"] = checkpoint.json_sha256(
                dict(original=contract["identity"]["dependencies"], diagnostic=implementation, arm=arm, factor=factor))
            ending = checkpoint.make_payload(contract=arm_contract, global_step=21, model=model, optimizer=optimizer)
            path = folder / "checkpoint-21/state.pt"
            path.parent.mkdir(mode=0o700)
            checkpoint.save_atomic(path, ending)
            reopened = checkpoint.load_checkpoint(path)
            checkpoint.validate_checkpoint(reopened, arm_contract, model, optimizer, native_rng=True)
            need(checkpoint.tree_sha256(reopened) == checkpoint.tree_sha256(ending),
                 "EXACT_CHECKPOINT21_NATIVE_BYTES_REOPEN")
            record = dict(global_step=21, loss=result["loss"], grad_norm=result["grad_norm"],
                          applied_lr=list(trace["applied_lr"]), operands_SHA256=trace["operands_SHA256"],
                          clipped_gradients_SHA256=trace["clipped_gradients_SHA256"],
                          starting_adapter_SHA256=payload["adapter_sha256"],
                          starting_state_SHA256=checkpoint.tree_sha256(payload["state"]),
                          starting_RNG_SHA256=checkpoint.tree_sha256(payload["rng"]),
                          ending_RNG_SHA256=checkpoint.tree_sha256(ending["rng"]),
                          ending_adapter_SHA256=ending["adapter_sha256"],
                          delta=delta(start, ending["state"]["trainable"]),
                          checkpoint_bytes=path.stat().st_size, checkpoint_SHA256=checkpoint.file_sha256(path))
            write(folder / "result.json", record)
            arms[arm] = record
        except Exception as exc:
            write(folder / "failure.json", dict(type=type(exc).__name__, attempted=arm in attempted,
                                               message_SHA256=sha256(str(exc).encode()).hexdigest()))
            raise
    try:
        join(arms["native_rate"], arms["half_rate"], reference)
    except ValueError as exc:
        write(output / "pair-join-failure.json", dict(type=type(exc).__name__, attempted_arms=attempted,
                                                     message_SHA256=sha256(str(exc).encode()).hexdigest()))
        raise
    result = dict(planned_arms=2, attempted_arms=attempted, valid_arms=2, nominal_training_steps=25, step=21,
                  archive_scalar_match=True, archived_step21_adapter_delta_available=False,
                  diagnostic_source=implementation, arms=arms, formal_qualification=False)
    write(output / "summary.json", result)
    return result
