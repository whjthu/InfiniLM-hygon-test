"""Discriminate native forward mode, repeatability, and zero-LoRA effects on one unchanged layer."""

from hashlib import sha256


def digest(tensor):
    import torch

    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return sha256(memoryview(raw).cast("B")).hexdigest()


def compare(actual, reference):
    import torch

    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        return {"same_type_and_extent": False, "exact_values": False}
    mismatches = int(actual.ne(reference).count_nonzero().item())
    out = {"same_type_and_extent": True, "exact_values": mismatches == 0,
           "mismatched_values": mismatches, "elements": actual.numel()}
    if actual.is_floating_point():
        delta = (actual.float() - reference.float()).abs()
        out["max_abs"] = delta.max().item()
        out["rms"] = torch.linalg.vector_norm(delta).item() / actual.numel() ** 0.5
        if actual.dtype == torch.bfloat16:
            # Map BF16 sign/magnitude bit patterns to numeric order; both zero signs coincide.
            a = actual.view(torch.int16).to(torch.int32)
            b = reference.view(torch.int16).to(torch.int32)
            a = torch.where(a < 0, 32768 - (a & 32767), 32768 + a)
            b = torch.where(b < 0, 32768 - (b & 32767), 32768 + b)
            out["max_bf16_ulp_distance"] = (a - b).abs().max().item()
    return out


def frozen_hashes(layer):
    return {name: {"sha256": digest(value), "shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in sorted(layer.named_parameters())}


def rng_checkpoint(device):
    import torch
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    return {"cpu": torch.get_rng_state(), "device": torch.cuda.get_rng_state(device),
            "tracker": {key: value.clone() for key, value in get_cuda_rng_tracker().get_states().items()}}


def restore_rng(state, device):
    import torch
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["device"], device)
    get_cuda_rng_tracker().set_states({key: value.clone() for key, value in state["tracker"].items()})


def rng_hashes(states):
    return {"cpu": digest(states["cpu"]), "device": digest(states["device"]),
            "tracker": {name: digest(state) for name, state in states["tracker"].items()}}


def shadow_distance(input_rows, native_rows, weight, bias=None):
    import torch

    expected = torch.nn.functional.linear(input_rows.float(), weight.float(), None if bias is None else bias.float())
    return {"native_vs_fp32_max_abs": (native_rows.float() - expected).abs().max().item(),
            "native_vs_fp32_rounded_bf16": compare(native_rows, expected.bfloat16())}


def capture(layer, native_forward, grad_enabled, base_rng, device, *, adapters=None):
    import torch

    def first(value):
        return value if isinstance(value, torch.Tensor) else value[0]

    tensors = {}
    qkv_inputs = []
    attention = layer.self_attention
    points = {"rmsnorm": layer.input_layernorm, "qkv": attention.linear_qkv,
              "attention_projection": attention.linear_proj, "attention": attention,
              "router_probabilities": layer.mlp.router, "moe": layer.mlp}

    if adapters is not None:
        points.update({"qkv_before_lora": adapters[0].base,
                       "attention_projection_before_lora": adapters[1].base})

    def hook(name):
        def receive(_module, inputs, result):
            if name == "router_probabilities":
                tensors["routing_map"] = result[1].detach().cpu().contiguous()
            if name == "qkv":
                qkv_inputs.append(inputs[0][:2].detach().cpu().contiguous())
            tensors[name] = first(result).detach().cpu().contiguous()
        return receive

    restore_rng(base_rng, device)
    before = rng_hashes(rng_checkpoint(device))
    handles = [module.register_forward_hook(hook(name)) for name, module in points.items()]
    try:
        with torch.set_grad_enabled(grad_enabled):
            result = native_forward()
        tensors["output"] = result.detach().cpu().contiguous()
    finally:
        for handle in handles:
            handle.remove()
    after = rng_hashes(rng_checkpoint(device))
    if len(qkv_inputs) != 1 or set(tensors) != set(points) | {"routing_map", "output"}:
        raise ValueError("The exact forward did not cover each native attention and routing boundary once")
    return result, tensors, qkv_inputs[0], {"grad_enabled": grad_enabled, "rng_before": before, "rng_after": after,
                                           "rng_changed": before != after}


def attribution(layer, native_forward, inject_zero_adapters, output_record, device, tp_rank, tp_size):
    import torch
    import torch.distributed as dist

    dropout = {name: module.p for name, module in layer.named_modules() if isinstance(module, torch.nn.Dropout)}
    if (not layer.training or layer.config.hidden_dropout != 0.0 or layer.config.attention_dropout != 0.0
            or any(dropout.values())):
        raise ValueError("The approved exact comparison uses train mode with both dropout controls zero")
    base_rng = rng_checkpoint(device)
    original = frozen_hashes(layer)
    projection = layer.self_attention.linear_qkv
    projection_weight = projection.weight.detach().cpu()
    projection_bias = projection.bias.detach().cpu() if projection.bias is not None else None

    control_graph, control, x, a = capture(layer, native_forward, True, base_rng, device)
    del control_graph
    repeat_graph, repeat, x_repeat, b = capture(layer, native_forward, True, base_rng, device)
    del repeat_graph
    _, no_grad, x_no_grad, c = capture(layer, native_forward, False, base_rng, device)
    adapters = inject_zero_adapters()
    if any(torch.count_nonzero(item.lora_b) for item in adapters):
        raise ValueError("The candidate does not have the original zero LoRA initialization")
    result, wrapped, x_wrapped, d = capture(layer, native_forward, True, base_rng, device, adapters=adapters)

    compared = {}
    order = ("rmsnorm", "qkv", "attention_projection", "attention", "router_probabilities", "routing_map", "moe", "output")
    for label, sample in (("unwrapped_grad_repeat", repeat), ("unwrapped_no_grad", no_grad), ("zero_lora_grad", wrapped)):
        boundaries = {key: compare(sample[key], control[key]) for key in order}
        compared[label] = {"first_different_stage": next((k for k in order if not boundaries[k]["exact_values"]), None),
                           "boundaries": boundaries}
    adapter_internals = {
        name: {"base_vs_unwrapped": compare(wrapped[name + "_before_lora"], control[name]),
               "after_vs_before_zero_add": compare(wrapped[name], wrapped[name + "_before_lora"])}
        for name in ("qkv", "attention_projection")
    }
    baseline_stable = compared["unwrapped_grad_repeat"]["first_different_stage"] is None
    adapter_equal = compared["zero_lora_grad"]["first_different_stage"] is None
    rng_stable = not any(row["rng_changed"] for row in (a, b, c, d))

    # Shadow just two tokens of the unchanged original QKV weight using FP32 CPU accumulation.
    qkv_rows = control["qkv"].shape[0]
    if qkv_rows % tp_size or not 0 <= tp_rank < tp_size or len(x) != 2 or projection_weight.shape[0] != control["qkv"].shape[-1]:
        raise ValueError("Cannot bind native all-gathered QKV tokens to the original local input rows")
    position = tp_rank * (qkv_rows // tp_size)
    shadow = {name: shadow_distance(inputs, values["qkv"][position:position + 2], projection_weight, projection_bias)
              for name, inputs, values in (("control", x, control), ("repeat", x_repeat, repeat),
                                           ("no_grad", x_no_grad, no_grad), ("zero_lora", x_wrapped, wrapped))}
    output_record("forward-attribution", ordinary_dropout=dropout, original_tensors=original, compared=compared,
                  adapter_internals=adapter_internals,
                  modes={"control": a, "repeat": b, "no_grad": c, "zero_lora": d}, qkv_shadow_fp32=shadow,
                  activation_sha256={name: {k: digest(v) for k, v in sample.items()}
                                     for name, sample in (("control", control), ("repeat", repeat),
                                                           ("no_grad", no_grad), ("zero_lora", wrapped))},
                  same_graph_strict_equality=baseline_stable and adapter_equal, rng_stable=rng_stable)
    accepted = torch.tensor(int(baseline_stable and adapter_equal and rng_stable), device=device)
    dist.all_reduce(accepted, op=dist.ReduceOp.MIN)
    if accepted.item() != 1:
        raise RuntimeError("The strict repeated-control and matched-grad zero-LoRA comparison failed; see native rank attribution")
    return result, adapters
