"""Fresh producer-only ordered AdamW slot witness and exact checkpoint readback."""
from hashlib import sha256
import json
import os
import re
import stat

COUNTS = [372]
SCHEMA = "minicpm.off_adamw.captured_slot_order.v1"
OLD_CPU = "d151ff45149a5c7061258f9e6220153a61e8beb9d4a06506f50eb5022ccaf6a9"
BEGIN = "optimizer-order-step-0.json"
FINAL = "optimizer-order-step-2.json"
SUMMARY = "off-optimizer-order.json"
NAME = re.compile(r"[A-Za-z0-9_.]{1,512}\Z")
HEX = re.compile(r"[a-f0-9]{64}\Z")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def pin(value):
    return sha256(wire(value)).hexdigest()


def wire(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def durable(path, value):
    content = wire(value)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(content).hexdigest()


def ids_from(groups):
    tracks = [row["params"] for row in groups]
    ids = [slot for group in tracks for slot in group]
    need([len(row) for row in tracks] == COUNTS and all(type(slot) is int and slot >= 0 for slot in ids)
         and len(set(ids)) == len(ids), "OFF_ORDER_EXACT_UNIQUE_SERIALIZED_SLOT_IDS")
    return tracks


def layout(optimizer, model, packed):
    pairs = [(name, param) for name, param in model.named_parameters(remove_duplicate=False) if param.requires_grad]
    by_id = {id(p): name for name, p in pairs}
    need(len(by_id) == len({n for n, _ in pairs}) == len(pairs) == sum(COUNTS)
         and all(NAME.fullmatch(name) for name, _ in pairs), "OFF_ORDER_EXACT_UNALIASED_NAMED_TRAINABLES")
    ids = ids_from(packed["param_groups"])
    live = [g["params"] for g in optimizer.param_groups]
    params = [p for group in live for p in group]
    need([len(group) for group in live] == COUNTS and len({id(p) for p in params}) == len(params)
         and set(by_id) == {id(p) for p in params}, "OFF_ORDER_SLOT_TO_PARAMETER_BIJECTION")
    return [[dict(id=slot, name=by_id[id(param)], shape=list(param.shape), dtype=str(param.dtype))
             for param, slot in zip(group, state_ids, strict=True)]
            for group, state_ids in zip(live, ids, strict=True)]


def project_state(packed, groups, torch):
    ids = ids_from(packed["param_groups"])
    need(ids == [[row["id"] for row in group] for group in groups]
         and set(packed["state"]) == {slot for group in ids for slot in group},
         "OFF_ORDER_EXACT_CHECKPOINT_SLOT_AND_STATE_ORDER")
    result = []
    for group in groups:
        for row in group:
            item = packed["state"][row["id"]]
            need(set(item) == {"step", "exp_avg", "exp_avg_sq"}, "OFF_ORDER_EXACT_ADAMW_STATE_FIELDS")
            step = item["step"]
            step_dtype = str(step.dtype) if isinstance(step, torch.Tensor) else type(step).__name__
            if isinstance(step, torch.Tensor):
                need(step.numel() == 1, "OFF_ORDER_SCALAR_COUNTER")
                step = step.item()
            need(type(step) in (int, float) and step == 2, "OFF_ORDER_EXACT_STEP2_COUNTER")
            fields = {}
            for field in ("exp_avg", "exp_avg_sq"):
                value = item[field]
                need(isinstance(value, torch.Tensor) and list(value.shape) == row["shape"]
                     and value.is_floating_point(), "OFF_ORDER_EXACT_MOMENT_SHAPE")
                cpu = value.detach().to(device="cpu").contiguous()
                need(bool(torch.isfinite(cpu).all()), "OFF_ORDER_FINITE_MOMENT")
                fields[field] = {"shape": list(cpu.shape), "dtype": str(cpu.dtype),
                                 "SHA256": sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()}
            result.append({"id": row["id"], "step": 2, "step_dtype": step_dtype, **fields})
    return result


def capture_final(optimizer, model, initial, torch):
    packed = optimizer.state_dict()
    current = layout(optimizer, model, packed)
    need(current == initial, "OFF_ORDER_LAYOUT_CHANGED_SINCE_TRAIN_BEGIN")
    for group, rows in zip(optimizer.param_groups, current, strict=True):
        for param, row in zip(group["params"], rows, strict=True):
            actual, serialized = optimizer.state[param], packed["state"][row["id"]]
            need(set(actual) == set(serialized) and all(actual[k] is serialized[k] for k in actual),
                 "OFF_ORDER_SERIALIZED_STATE_DIRECTLY_BOUND_TO_LIVE_PARAMETER")
    return project_state(packed, current, torch)


def read_bound(path, limit, decode, expected=None):
    before = path.lstat()
    def stamp(row):
        return row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns, (row.st_ctime_ns if os.name == "posix" else None)
    need(path.resolve(strict=True) == path and stat.S_ISREG(before.st_mode) and 0 < before.st_size <= limit,
         "OFF_ORDER_CANONICAL_BOUNDED_ARTIFACT")
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)), "rb") as fp:
        need(stamp(before) == stamp(os.fstat(fp.fileno())), "OFF_ORDER_OPENED_EXACT_ARTIFACT")
        digest = sha256()
        total = 0
        while raw := fp.read(1 << 20):
            total += len(raw)
            need(total <= limit, "OFF_ORDER_READ_LIMIT")
            digest.update(raw)
        actual = {"SHA256": digest.hexdigest(), "bytes": total}
        need(total == before.st_size and (expected is None or actual == expected), "OFF_ORDER_ARTIFACT_PIN")
        fp.seek(0)
        value = decode(fp)
        need(stamp(before) == stamp(os.fstat(fp.fileno())) == stamp(path.lstat()), "OFF_ORDER_UNCHANGED_ARTIFACT")
        return value, actual


def read_rank_proof(run, request, inventory):
    need(type(request) is str and re.fullmatch(r"[0-9a-f]{32}", request)
         and request != "c6dab1cb20894c45a2bf140a15fb0f2f"
         and run.name == "training-minicpm-off-order2-miopen-" + request[:12], "OFF_ORDER_FRESH_ONLY_NAMESPACE")
    witness = run / "continuous/train/minicpm-usgs-witness"
    layouts, moments, ranks = [], [], []
    for rank in range(8):
        parent = witness / f"rank-{rank:02d}"
        paths = (parent / BEGIN, parent / FINAL)
        saved, pins = zip(*(read_bound(path, 2 << 20, json.load) for path in paths), strict=True)
        for row, step in zip(saved, (0, 2), strict=True):
            need(row["schema"] == SCHEMA and row["request"] == request and row["rank"] == rank
                 and row["step"] == step, "OFF_ORDER_FRESH_RANK_STEP_DENOMINATOR")
        layouts.append(saved[0]["groups"])
        moments.append(saved[1]["moments"])
        need(saved[1]["groups_SHA256"] == pin(layouts[-1]), "OFF_ORDER_SAME_INITIAL_LAYOUT")
        ranks.append({"rank": rank, "begin": pins[0], "step2": pins[1]})
    need(all(row == layouts[0] for row in layouts) and all(row == moments[0] for row in moments)
         and len(moments[0]) == sum(COUNTS), "OFF_ORDER_EIGHT_RANK_LAYOUT_AND_MOMENT_AGREEMENT")
    return {"schema": SCHEMA, "request": request, "original_5624_archive_SHA256": OLD_CPU, "ranks": ranks,
            "ordered_groups_SHA256": pin(layouts[0]), "ordered_step2_moments_SHA256": pin(moments[0]),
            "optimizer_pt": inventory["files"]["optimizer.pt"]}, layouts[0], moments[0]


def verify_checkpoint(packed, groups, moments, adapter, torch):
    need(project_state(packed, groups, torch) == moments, "OFF_ORDER_CHECKPOINT_MOMENTS_EXACT_EQUAL")
    source = [name_shape(row) for group in groups for row in group]
    saved = {name: (list(tensor.shape), str(tensor.dtype)) for name, tensor in adapter.items()}
    need(len(source) == len(dict(source)) == len(saved) and dict(source) == saved,
         "OFF_ORDER_CANONICAL_ADAPTER_NAMES_SHAPES_AND_DTYPES_BOUND")


def name_shape(row):
    name = row["name"]
    for side in ("lora_A", "lora_B"):
        suffix = f".{side}.default.weight"
        if name.endswith(suffix):
            return name.removesuffix(suffix) + f".{side}.weight", (row["shape"], row["dtype"])
    raise ValueError("OFF_ORDER_EXACT_NATIVE_LORA_PARAMETER_NAME")
