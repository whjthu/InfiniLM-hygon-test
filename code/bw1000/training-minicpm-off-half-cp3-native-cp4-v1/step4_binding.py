"""Bind the original CP3 and the eight archived rank-local update-4 inputs."""
from hashlib import sha256
import json
import os
from pathlib import Path
import stat

import ordered_optimizer as order


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014/results")
REQUEST = "9c0243d5cce74f068b9b6eaa31572267"
CP3_SCOPE = "77cffcb6fdb6445d9dffada6840e587f"
CONTROL_SCOPE = "5be85fdaad2d4dfba7b6d08f2b0063df"
CP3_RUN = ROOT / ("training-minicpm-off-order2-miopen-" + CP3_SCOPE[:12])
CONTROL_RUN = ROOT / ("training-minicpm-off-order2-miopen-" + CONTROL_SCOPE[:12])
CP3_INSPECTION = ROOT / "minicpm-6329-cp3-cpu-f1d3f635573d4f109b1c01db63eeb54e"
INVENTORY = CP3_INSPECTION / "inventory.json"
INVENTORY_SHA = "f81c460619b33f7301a650c1055df53323797848be370bfea4c40c6aca370aab"
CHECKPOINT = CP3_RUN / "resumed/train/checkpoint-3"
WITNESS_DIR = "resumed/train/minicpm-usgs-witness"
CORE = {"trainer_state.json", "args.json", "adapter_config.json", "adapter_model.safetensors",
        "optimizer.pt", "scheduler.pt", *(f"rng_state_{rank}.pth" for rank in range(8))}
ANCILLARY = {"README.md", "additional_config.json", "training_args.bin"}
INPUT_FIELDS = {"full_input", "global_step", "ordinal", "runtime_cursor", "tokens"}
NATIVE_LR = 6e-5
NEXT_LR = 8e-5
NOMINAL_LR = 1e-4


def need(ok, why):
    if not ok:
        raise ValueError(why)


def hash_projection(value):
    # Historical authenticated readback used default JSON separators and no LF.
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read(path, limit, pin, *, readonly=True, decode=json.load):
    def checked(fp):
        need(not readonly or os.fstatvfs(fp.fileno()).f_flag & os.ST_RDONLY, "EXACT_STEP4_READONLY_SOURCE")
        return decode(fp)
    require_pin = pin if type(pin) is dict else None
    value, actual = order.read_bound(path, limit, checked, require_pin)
    need(type(pin) is dict or actual["SHA256"] == pin, "EXACT_STEP4_SOURCE_DIGEST")
    return value


def original_rank(rank, *, readonly=True):
    if type(rank) is not int or not 0 <= rank < 8:
        raise ValueError("EXACT_STEP4_RANK")
    pins = json.loads(Path(__file__).with_name("STEP4_RANK_PINS.json").read_bytes())
    proof = pins[rank]
    folder = CONTROL_RUN / WITNESS_DIR / f"rank-{rank:02d}"
    value = read(folder / "result.json", 256 << 10, proof["original_result"], readonly=readonly)
    return extract(rank, value, proof)


def extract(rank, value, proof):
    selected = value["inputs"][4:8]
    after = [row for row in value["steps"] if row["global_step"] == 4]
    need(proof["rank"] == value["rank"] == rank and value["world_size"] == 8 and len(selected) == 4
         and len(after) == 1 and sorted(after[0]) == proof["step_fields"] == ["global_step", "state"]
         and [row["ordinal"] for row in selected] == [5, 6, 7, 8]
         and [row["runtime_cursor"]["micro_in_update"] for row in selected] == [1, 2, 3, 4]
         and all(set(row) == INPUT_FIELDS and row["global_step"] == 3
                 and row["runtime_cursor"]["actual_accumulation_group_size"] == 4 for row in selected)
         and hash_projection(selected) == proof["step4_4inputs_metadata_sha"],
         "EXACT_5746_STEP4_RANK_INPUT_BLOCK")
    return selected


def check_input(row, expected, local_index):
    """Compare all fields. Native observation ordinals count from their local resume."""
    need(set(row) == set(expected) == INPUT_FIELDS and 1 <= local_index <= 4
         and row["ordinal"] == local_index and expected["ordinal"] == local_index + 4
         and (row | {"ordinal": local_index + 4}) == expected, "EXACT_LIVE_STEP4_NATIVE_INPUT_PROJECTION")


def inventory(*, readonly=True, rehash_ancillary=False):
    value = read(INVENTORY, 64 << 10, INVENTORY_SHA, readonly=readonly)
    pins = value["files"]
    need(value["original_scope"] == CP3_SCOPE and value["original_GPU"] == "1103606.6329"
         and value["original_post"] == "1103606.6330" and value["original_producer_inventory"] is None
         and set(pins) == CORE | ANCILLARY and CHECKPOINT.resolve(strict=True) == CHECKPOINT
         and {path.name for path in CHECKPOINT.iterdir()} == set(pins),
         "EXACT_6355_INVENTORY_ORIGINAL_17_MEMBERS")
    members = set(pins) if rehash_ancillary else ANCILLARY
    for name in members:
        read(CHECKPOINT / name, 256 << 20, pins[name], readonly=readonly, decode=lambda _: None)
    return value


def load_cp3_order(order_module, old_binding):
    # The .6329 optimizer used the pinned .5725 order and its half-LR wrapper
    # verified same group object, parameter order and fields on actual raw return.
    _, groups, _, producer = old_binding(order_module)
    value = inventory()
    return {name: value["files"][name] for name in CORE}, groups, value["rank_state"], producer


def schedule(state, group, epoch):
    wanted_lr = {3: NATIVE_LR, 4: NEXT_LR}[epoch]
    need(state["last_epoch"] == epoch and state["_step_count"] == epoch + 1
         and state["base_lrs"] == [NOMINAL_LR] and state["_last_lr"] == [wanted_lr]
         and group["lr"] == wanted_lr and group["initial_lr"] == NOMINAL_LR,
         "EXACT_NO_OVERRIDE_NATIVE_WARMUP_SCHEDULER_STEP")


def verify_slots(order_module, optimizer, model, groups, torch, epoch):
    packed = optimizer.state_dict()
    current = order_module.layout(optimizer, model, packed)
    require_live_slots(order_module, optimizer, current, groups, packed, torch, epoch)
    return packed


def require_live_slots(order_module, optimizer, current, expected, packed, torch, epoch):
    need(current == expected and len(packed["state"]) == 372 and
         set(packed["state"]) == set(order_module.ids_from(packed["param_groups"])[0]),
         "EXACT_372_LIVE_NAMED_AND_SERIALIZED_SLOT_ORDER")
    for group, rows in zip(optimizer.param_groups, current, strict=True):
        for param, row in zip(group["params"], rows, strict=True):
            slot = optimizer.state[param]
            saved = packed["state"][row["id"]]
            need(set(slot) == {"step", "exp_avg", "exp_avg_sq"} == set(saved)
                 and all(slot[key] is saved[key] for key in slot)
                 and torch.is_tensor(slot["step"]) and slot["step"].numel() == 1 and slot["step"].item() == epoch
                 and all(list(slot[key].shape) == row["shape"] and bool(torch.isfinite(slot[key]).all())
                         for key in ("exp_avg", "exp_avg_sq")), "EXACT_LIVE_NAMED_FINITE_ADAMW_MOMENTS")
