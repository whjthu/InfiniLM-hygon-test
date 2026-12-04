"""Fingerprint real MoE boundaries without replacing the router, experts or reducer."""

from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module
from inspect import getsourcefile, signature
from pathlib import Path
from unittest.mock import patch


BOUNDARIES = (
    "expert_input",
    "expert_output",
    "reverse_all_to_all",
    "unpermute_input",
    "unpermute_output",
)
SOURCE_PINS = {
    "megatron.core.transformer.moe.experts": "32e1a36533a217599b20cdc2a47285f0e8af19716a7a1b10db8fe421c8b24fef",
    "megatron.core.transformer.moe.moe_layer": "189b0ce590ca1cb9fd8b8c33c2df8e2205e5def7d58dbb8dfd1829a5526553e3",
    "megatron.core.transformer.moe.moe_utils": "b20192e71b54ed07b00f9e3d0bbd7daf470cb9ea3dc3037c20f544528e56f14f",
    "megatron.core.transformer.moe.token_dispatcher": "7af2746153268f5c5f7f03d7a340092541b633fbc8faa10f666d6ddbdf98be0a",
}


def raw_sha(buffer):
    return sha256(memoryview(buffer).cast("B")).hexdigest()


def fingerprint_tensor(tensor):
    import torch

    snapshot = tensor.detach().to(device="cpu", copy=True).contiguous()
    raw = raw_sha(snapshot.reshape(-1).view(torch.uint8).numpy())
    numeric = raw
    if snapshot.is_floating_point():
        if not torch.isfinite(snapshot).all():
            raise ValueError("A MoE boundary contains non-finite values")
        # Keep both fingerprints. Opposite signs of zero compare as equal values.
        snapshot.masked_fill_(snapshot == 0, 0.0)
        numeric = raw_sha(snapshot.reshape(-1).view(torch.uint8).numpy())
    return {"dtype": str(snapshot.dtype), "shape": list(snapshot.shape), "bytes": snapshot.nbytes,
            "raw_sha256": raw, "numeric_sha256": numeric}


def describe(value):
    import torch

    if isinstance(value, torch.Tensor):
        return fingerprint_tensor(value)
    if value is None or type(value) in (bool, int, str):
        return value
    if isinstance(value, (tuple, list, torch.Size)):
        return [describe(item) for item in value]
    if isinstance(value, dict):
        return {name: describe(item) for name, item in value.items()}
    raise TypeError(f"Unsupported MoE boundary argument: {type(value).__name__}")


def equivalent(left, right, key):
    if isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            return False
        if "numeric_sha256" in left:
            return all(left[n] == right[n] for n in ("dtype", "shape", "bytes", key))
        return all(equivalent(left[name], right[name], key) for name in left)
    if isinstance(left, list):
        return (isinstance(right, list) and len(left) == len(right)
                and all(equivalent(a, b, key) for a, b in zip(left, right)))
    return type(left) is type(right) and left == right


class BoundaryTrace:
    def __init__(self, fingerprint=describe):
        self.events = {}
        self.fingerprint = fingerprint

    def record(self, stage, value):
        cursor = len(self.events)
        if cursor >= len(BOUNDARIES) or stage != BOUNDARIES[cursor]:
            raise ValueError(f"Unexpected, duplicate, or out-of-order MoE boundary: {stage}")
        self.events[stage] = self.fingerprint(value)

    def completed(self):
        if tuple(self.events) != BOUNDARIES:
            raise ValueError("Incomplete trace of the exact MoE path")
        return self.events


def compare_boundaries(reference, actual):
    if tuple(reference) != BOUNDARIES or tuple(actual) != BOUNDARIES:
        raise ValueError("Compare only complete native traces in execution order")
    checks = {
        name: {"same_numeric": equivalent(reference[name], actual[name], "numeric_sha256"),
               "same_raw": equivalent(reference[name], actual[name], "raw_sha256")}
        for name in BOUNDARIES
    }
    first = next((name for name, result in checks.items() if not result["same_numeric"]), None)
    return {"first_numeric_difference": first, "boundaries": checks,
            "isolates_unpermute": first == "unpermute_output"}


def verify_combine_edge(events):
    returned = events["reverse_all_to_all"]
    input_tensor = events["unpermute_input"]["permuted_tokens"]
    if not equivalent(returned, input_tensor, "raw_sha256"):
        raise ValueError("Reverse all-to-all output is not the exact unpermute tensor")


def verify_provider(layer):
    import torch

    moe = layer.mlp
    experts = moe.experts
    dispatcher = moe.token_dispatcher
    actual_types = (type(moe), type(experts), type(dispatcher))
    expected_names = ("MoELayer", "SequentialMLP", "MoEAlltoAllTokenDispatcher")
    if tuple(role.__name__ for role in actual_types) != expected_names:
        raise ValueError("The native layer did not select the pinned sequential all-to-all MoE")
    for name, expected in SOURCE_PINS.items():
        source = Path(getsourcefile(import_module(name)))
        if sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected bytes in the original MoE provider: {name}")
    dtk_module = import_module(type(dispatcher).__module__)
    if (dtk_module.unpermute is not import_module("megatron.core.transformer.moe.moe_utils").unpermute
            or moe.config.moe_permute_fusion or dispatcher.drop_and_pad or dispatcher.shared_experts is not None):
        raise ValueError("The underlying combine contract differs from the original unpadded unfused route")
    return {"provider_sha256": SOURCE_PINS, "types": list(expected_names),
            "deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
            "fused": False, "drop_and_pad": False, "shared_experts": False}


@contextmanager
def trace_moe(layer, trace):
    moe = layer.mlp
    experts = moe.experts
    dispatcher = moe.token_dispatcher
    dtk_module = import_module(type(dispatcher).__module__)
    original_unpermute = dtk_module.unpermute
    original_combine = dispatcher.token_combine
    expert_signature = signature(experts.forward)
    unpermute_signature = signature(original_unpermute)

    def expert_inputs(_module, args, kwargs):
        call = expert_signature.bind(*args, **kwargs)
        call.apply_defaults()
        trace.record("expert_input", dict(call.arguments))

    def expert_outputs(_module, _args, output):
        trace.record("expert_output", output)

    def reverse_all_to_all(*args, **kwargs):
        result = original_combine(*args, **kwargs)
        trace.record("reverse_all_to_all", result)
        return result

    def unpermute(*args, **kwargs):
        call = unpermute_signature.bind(*args, **kwargs)
        call.apply_defaults()
        trace.record("unpermute_input", dict(call.arguments))
        result = original_unpermute(*args, **kwargs)
        trace.record("unpermute_output", result)
        return result

    start = experts.register_forward_pre_hook(expert_inputs, with_kwargs=True)
    end = experts.register_forward_hook(expert_outputs)
    try:
        with patch.object(dispatcher, "token_combine", reverse_all_to_all):
            with patch.object(dtk_module, "unpermute", unpermute):
                yield
    finally:
        start.remove()
        end.remove()
