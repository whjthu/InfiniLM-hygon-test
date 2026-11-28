"""Bounded projections of exact optimizer ordering, with no exported parameter names."""
from collections import Counter
from hashlib import sha256
import json


def need(ok, code):
    if not ok:
        raise ValueError(code)


def pin(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def first_difference(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right)) if len(left) != len(right) else None


def saved_groups(value, torch):
    need(set(value) == {"state", "param_groups"} and isinstance(value["param_groups"], list)
         and isinstance(value["state"], dict) and 1 <= len(value["param_groups"]) <= 32, "EXACT_SAVED_ADAMW_SCHEMA")
    groups = value["param_groups"]
    states = value["state"]
    ordered = [item for group in groups for item in group["params"]]
    need(0 < len(ordered) <= 4096 and all(type(i) is int and 0 <= i < 2**31 for i in ordered)
         and all(type(i) is int for i in states)
         and len(set(ordered)) == len(ordered) and set(ordered) == set(states), "EXACT_SERIALIZED_ADAMW_STATE_IDS")
    shapes = {}
    for item, state in states.items():
        count = state["step"]
        if isinstance(count, torch.Tensor):
            need(count.device.type == "cpu" and count.numel() == 1, "EXACT_SAVED_CPU_COUNTER")
            count = count.item()
        need(type(count) in (int, float) and count == 2, "SAVED_ADAMW_COUNTER_IS_TWO")
        left, right = state["exp_avg"], state["exp_avg_sq"]
        need(isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor) and left.device.type == right.device.type == "cpu"
             and left.shape == right.shape and 0 < left.numel() <= 32*1024**2, "SAVED_CPU_MOMENT_SHAPES")
        shapes[item] = tuple(map(int, left.shape))
    return groups, shapes


def named_groups(opt_groups, named):
    lookup = {id(param): name for name, param in named}
    need(len(lookup) == len(named) and len({name for name, _ in named}) == len(named)
         and all(param.requires_grad for _, param in named), "DISTINCT_NATIVE_NAMED_TRAINABLES")
    coverage = [p for group in opt_groups for p in group["params"]]
    need(len(coverage) == len(lookup) and set(lookup) == {id(p) for p in coverage},
         "OPTIMIZER_PARAMETER_OBJECT_BIJECTION")
    return [[lookup[id(p)] for p in group["params"]] for group in opt_groups]


def project(saved, saved_shapes, live, named, sorted_names):
    shapes = {name: tuple(map(int, p.shape)) for name, p in named}
    groups = named_groups(live, named)
    flat = [name for group in groups for name in group]
    by_saved = [group["params"] for group in saved]
    by_save_shape = [[saved_shapes[item] for item in group] for group in by_saved]
    by_live_shape = [[shapes[name] for name in group] for group in groups]
    names_present = [group.get("param_names") is not None for group in saved]
    saved_named = []
    for group, present in zip(saved, names_present):
        value = group.get("param_names")
        if present:
            need(isinstance(value, (list, tuple)) and len(value) == len(group["params"])
                 and all(type(name) is str and 0 < len(name) <= 512 for name in value)
                 and len(value) == len(set(value)), "SAVED_NATIVE_OPTIONAL_PARAM_NAMES")
            saved_named.append(list(value))
        else:
            saved_named.append([])
    options = ("weight_decay", "betas", "eps", "amsgrad", "maximize", "capturable", "differentiable", "foreach", "fused")
    options_left, options_right = [], []
    for left, right in zip(saved, live):
        seen = [key for key in options if key in left and key in right]
        need(all(left[key] is None or type(left[key]) in (int, float, bool, tuple, list) for key in seen),
             "TYPED_SAVED_ADAMW_OPTIONS")
        for key in seen:
            a, b = left[key], right[key]
            options_left.append(list(a) if isinstance(a, tuple) else a)
            options_right.append(list(b) if isinstance(b, tuple) else b)
    global_count = Counter(shapes.values())
    size_diff = first_difference(list(map(len, by_saved)), list(map(len, groups)))
    shape_diffs = [first_difference(a, b) for a, b in zip(by_save_shape, by_live_shape)]
    logical_pairs = [[(number, name) for number, name in zip(a, b)] for a, b in zip(by_saved, groups)]
    return dict(
        saved_group_count=len(saved), native_group_count=len(live),
        saved_parameter_counts=[len(x) for x in by_saved], native_parameter_counts=[len(x) for x in groups],
        saved_ordered_state_ids_SHA256=pin(by_saved), saved_ordered_moment_shape_SHA256=pin(by_save_shape),
        native_ordered_shape_SHA256=pin(by_live_shape), native_optimizer_named_group_SHA256=pin(groups),
        native_model_traversal_SHA256=pin([name for name, _ in named]), native_gate_sorted_names_SHA256=pin(sorted_names),
        first_diff_group_size=size_diff,
        first_diff_optimizer_vs_sorted_names=first_difference(flat, sorted_names),
        first_diff_optimizer_vs_model_traversal=first_difference(flat, [n for n, _ in named]),
        first_diff_state_shape_by_group=shape_diffs,
        first_diff_comparable_adamw_option=first_difference(options_left, options_right),
        comparable_adamw_option_count=len(options_left), saved_groups_with_names=sum(names_present),
        saved_named_group_SHA256=pin(saved_named) if any(names_present) else None,
        first_diff_saved_names_by_group=[first_difference(a, b) if present else None
                                         for a, b, present in zip(saved_named, groups, names_present)],
        shared_shape_saved_slot_count=sum(global_count[shape] > 1 for shape in saved_shapes.values()),
        shape_compatible_current_position_mapping_SHA256=pin(logical_pairs)
        if size_diff is None and all(value is None for value in shape_diffs) else None,
        serialized_names_confirmed=(len(saved) == len(groups) and all(names_present) and saved_named == groups))
