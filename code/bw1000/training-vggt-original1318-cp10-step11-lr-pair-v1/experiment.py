"""Exact nominal-25 VGGT backend observation and one-step intervention."""
from hashlib import sha256
import math
import re


BACKEND = "762fc0d74a6ebb3ebbd052a8bdfbe302477a518a6868ec322bd89ef07e16c998"
CP10 = "cadc004d4055d62226baefa7aa01e1be1fed1a4f40b64a6774c18bf51f896dae"
CP10_BOUNDARY = "195fd7202d40fd0a32e1876ffb12451725f01cbee7641c9716575fc28cd37430"
BUNDLE = "fdc6b68196db7403a00dada66bda274d08d737e83336cb4c3758362f7438b14c"
CP10_BYTES = 2594191443
RATES = {"native": 2e-5, "half": 1e-5}
SCALARS = ("loss", "grad_norm", "camera_head_grad_norm_before_clip")
HEX = re.compile("[0-9a-f]{64}")


def need(ok, code):
    if not ok:
        raise ValueError(code)


def instrument(raw):
    need(sha256(raw).hexdigest() == BACKEND, "EXACT_DEPLOYED_3493_BACKEND")
    edits = {
        "        resume_boundary_validated = True\n":
            "        resume_boundary_validated = True\n"
            "    _step11_restored(resume_payload, restored, completed_global_step, final_global_step,\n"
            "                     resume_checkpoint_sha, optimizer, trainable_module)\n"
            "    final_global_step, checkpoint_steps = 11, {11}\n",
        "        optimizer.step()\n":
            "        applied = _step11_adamw(torch, optimizer, trainable_module, batch, global_optimizer_step)\n",
        '            "step": float(global_optimizer_step),\n':
            '            **applied,\n            "step": float(global_optimizer_step),\n',
    }
    for old, new in edits.items():
        before = old.encode()
        need(raw.count(before) == 1, "EXACT_RESUME_AND_ADAMW_SOURCE_ANCHOR")
        raw = raw.replace(before, new.encode())
    return raw


def apply_adamw(torch, optimizer, rate):
    need(type(optimizer) is torch.optim.AdamW and len(optimizer.param_groups) == 1, "EXACT_NATIVE_ADAMW_GROUP")
    group, = optimizer.param_groups
    need(group["lr"] == RATES["native"] and rate in RATES.values(), "EXACT_ORIGINAL_RATE_AT_STEP11")
    group["lr"] = rate
    try:
        applied = group["lr"]
        optimizer.step()
    finally:
        group["lr"] = RATES["native"]
    return applied


def project(backend, payload, step):
    tree = backend.resume_common.tree_sha256
    need(set(payload) == {"metadata", "state", "rng", "integrity_sha256"}, "EXACT_NATIVE_CHECKPOINT_SCHEMA")
    meta = payload["metadata"]
    contract = meta["contract"]
    need(contract["seed"] == 20260911 and contract["warmup_steps"] == 5 and contract["max_steps"] == 20
         and contract["device_ids"] == [0] and len(contract["view_order"]) == 8
         and meta == backend._vggt_boundary_metadata(contract, step), "EXACT_NOMINAL_25_CHECKPOINT_BOUNDARY")
    boundary = tree({key: value for key, value in payload.items() if key != "integrity_sha256"})
    state = payload["state"]
    optimizer = state["optimizer"]
    need(set(state) == {"camera_head", "optimizer", "optimizer_placements"}
         and boundary == payload["integrity_sha256"] and len(optimizer["param_groups"]) == 1
         and optimizer["param_groups"][0]["lr"] == RATES["native"] and optimizer["state"]
         and set(optimizer["state"]) == set(optimizer["param_groups"][0]["params"]) == set(state["optimizer_placements"])
         and all(slot["step"].numel() == 1 and slot["step"].item() == step for slot in optimizer["state"].values()),
         "EXACT_CHECKPOINT_INTEGRITY_ALL_ADAMW_STEPS_AND_SAVED_RATE")
    return dict(global_step=step, next_global_step=meta["next_global_optimizer_step"],
                next_batch_cursor=meta["next_batch_cursor"], contract_SHA256=tree(contract),
                full_boundary_SHA256=boundary, model_SHA256=tree(state["camera_head"]),
                optimizer_SHA256=tree(optimizer), optimizer_placements_SHA256=tree(state["optimizer_placements"]),
                rng_SHA256=tree(payload["rng"]), camera_named_tensors=len(state["camera_head"]),
                optimizer_slots=len(optimizer["state"]), saved_optimizer_lr=RATES["native"])


def row_gate(row, arm):
    need(row["global_optimizer_step"] == 11 and row["next_global_optimizer_step"] == 12 and row["batch_cursor"] == 2
         and row["applied_lr"] == RATES[arm] and row["optimizer_returned"] is True
         and all(math.isfinite(row[k]) for k in SCALARS)
         and min(row["grad_norm"], row["camera_head_grad_norm_before_clip"]) > 0.0
         and all(HEX.fullmatch(row[k]) for k in ("input_SHA256", "head_before_SHA256", "head_after_SHA256"))
         and row["head_before_SHA256"] != row["head_after_SHA256"], "EXACT_POSITIVE_STEP11_NATIVE_UPDATE")


def pair(arms, reference):
    a, b = (arms[key] for key in RATES)
    for key, record in arms.items():
        row_gate(record["row"], key)
    need(a["process"] != b["process"] and a["gpu_step"] == b["gpu_step"] and a["request"] == b["request"]
         and a["assigned_PCI"] == b["assigned_PCI"] and a["restored"] == b["restored"]
         and a["restored"]["full_boundary_SHA256"] == CP10_BOUNDARY, "EXACT_SAME_CP10_AND_ONE_CARD_TWO_PROCESSES")
    base, half = a["row"], b["row"]
    base_cp, half_cp = a["checkpoint"], b["checkpoint"]
    need(base_cp["contract_SHA256"] == half_cp["contract_SHA256"] == a["restored"]["contract_SHA256"]
         and (base_cp["global_step"], half_cp["global_step"]) == (11, 11)
         and base_cp["next_global_step"] == half_cp["next_global_step"] == 12
         and base_cp["next_batch_cursor"] == half_cp["next_batch_cursor"] == 3
         and base_cp["saved_optimizer_lr"] == half_cp["saved_optimizer_lr"] == RATES["native"],
         "EXACT_CP11_CONTINUATION_BOUNDARIES")
    errors = {"historical_native": {k: abs(base[k] - reference[k]) for k in SCALARS},
              "native_vs_half_preupdate": {k: abs(base[k] - half[k]) for k in SCALARS}}
    equal = {k: base_cp[k] == half_cp[k] for k in ("optimizer_SHA256", "optimizer_placements_SHA256", "rng_SHA256")}
    equal["actual_batch"] = base["input_SHA256"] == half["input_SHA256"]
    equal["before_update_camera_head"] = base["head_before_SHA256"] == half["head_before_SHA256"]
    changed_between_arms = base_cp["model_SHA256"] != half_cp["model_SHA256"]
    return dict(planned_updates=2, actual_updates=2, final_step_each=11, nominal_total=25,
                learning_rates=RATES, saved_optimizer_lr=RATES["native"], errors=errors, equal=equal,
                CP11_camera_head_differs_between_arms=changed_between_arms,
                qualified=all(equal.values()) and changed_between_arms and
                all(value <= 1e-6 for group in errors.values() for value in group.values()),
                formal_CO3D=False, domain_effect_evaluated=False)
