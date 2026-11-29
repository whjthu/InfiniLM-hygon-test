"""Trace the original native stopping decision after each selected token."""

from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
import inspect
from pathlib import Path


CAP = 128
HF_GENERATION = "dde2df36821c0d724b5af47cb0ff71c3c4c1990c86d81b821911127ae4dc1254"
HF_STOPPING = "e8b5f2cef067dde6b1202a2f77e09495cde63828dbce038ce171a5fb4620ea88"


def need(condition, code):
    if not condition:
        raise ValueError(code)


def eos_members(values):
    if type(values) is int:
        values = [values]
    elif hasattr(values, "detach"):
        need(values.ndim <= 1 and 0 < values.numel() <= 64 and not values.is_floating_point(),
             "EOS_TENSOR_BOUNDARY")
        values = values.detach().reshape(-1).cpu().tolist()
    need(type(values) in (tuple, list) and 0 < len(values) <= 64
         and all(type(value) is int and value >= 0 for value in values), "EOS_ID_BOUNDARY")
    return frozenset(values)


def provider_pin(fn, expected):
    path = Path(inspect.getsourcefile(inspect.unwrap(fn))).resolve(strict=True)
    with path.open("rb") as stream:
        raw = stream.read((4 << 20) + 1)
    need(len(raw) <= 4 << 20 and sha256(raw).hexdigest() == expected, "NATIVE_HF_PROVIDER_CHANGED")


def summarize(tokens, stopped, eos, raw, finish):
    need(len(tokens) == len(stopped) and 0 < len(tokens) <= CAP
         and all(type(value) is int and value >= 0 for value in tokens)
         and all(type(value) is bool for value in stopped), "INCOMPLETE_NATIVE_ITERATION_TRACE")
    eos_at = [idx + 1 for idx, value in enumerate(tokens) if value in eos]
    stop_at = [idx + 1 for idx, value in enumerate(stopped) if value]
    continued_after_stop = any(idx < len(tokens) for idx in stop_at)
    eos_without_stop = any(not stopped[idx - 1] for idx in eos_at)
    matches = type(raw) is list and tokens == raw
    reason = finish if finish in ("eos", "stop", "length") else "other"
    if not matches:
        result = "CONTINUATION_DIFFERS_FROM_NATIVE_STEPS"
    elif eos_without_stop:
        result = "EOS_SELECTED_WITHOUT_STOP"
    elif continued_after_stop:
        result = "CONTINUED_AFTER_NATIVE_STOP"
    elif eos_at:
        result = "EOS_STOP_CONFIRMED" if reason in ("eos", "stop") else "EOS_FINISH_REASON_MISMATCH"
    elif len(tokens) == CAP:
        result = "CAP_WITHOUT_EOS" if stopped[-1] and reason == "length" else "CAP_STOP_MISMATCH"
    else:
        result = "OTHER_NATIVE_STOP" if stopped[-1] and reason == "stop" else "EARLY_END_MISMATCH"
    return dict(outcome=result, generated_positions=len(tokens), eos_positions=eos_at,
                native_stop_positions=stop_at, eos_without_stop=eos_without_stop,
                continued_after_native_stop=continued_after_stop, finish_reason=reason,
                traced_continuation_matches_native=matches)


class NativeStopTrace:
    def __init__(self, torch):
        self.torch = torch
        self.eos = None
        self.prompt_width = None
        self.tokens = []
        self.stops = []

    def wrap(self, original, list_type, eos_type, length_type, config):
        need(self.eos is None and type(original) is list_type and 1 <= len(original) <= 16,
             "ORIGINAL_NATIVE_STOP_LIST")
        eos, = [item for item in original if type(item) is eos_type]
        limit, = [item for item in original if type(item) is length_type]
        self.eos = eos_members(eos.eos_token_id)
        need(self.eos == eos_members(config.eos_token_id) == eos_members(config._eos_token_tensor)
             and config.do_sample is False and config.num_beams == 1 and config.max_new_tokens == CAP,
             "UNCHANGED_NATIVE_GREEDY_POLICY")
        self.prompt_width = limit.max_length - CAP
        need(0 < self.prompt_width <= 4096, "NATIVE_PROMPT_WIDTH")
        trace = self

        class ObservedStopList(list_type):
            def __call__(self, input_ids, scores, **kwargs):
                result = original(input_ids, scores, **kwargs)
                trace.observe(input_ids, result)
                return result

        return ObservedStopList(original)

    def observe(self, ids, result):
        count = len(self.tokens) + 1
        need(count <= CAP and tuple(ids.shape) == (1, self.prompt_width + count)
             and tuple(result.shape) == (1,) and result.dtype == self.torch.bool
             and result.device == ids.device, "SEQUENTIAL_NATIVE_STOP_INPUT")
        # Retain two scalars per step. Copying a view would keep entire prefixes live.
        self.tokens.append(ids[0, -1].detach().clone())
        self.stops.append(result[0].detach().clone())

    def finish(self, raw, reason):
        need(self.eos is not None and self.tokens, "NATIVE_ITERATIONS_NOT_OBSERVED")
        tokens = self.torch.stack(self.tokens).cpu().tolist()
        stops = self.torch.stack(self.stops).cpu().tolist()
        return summarize(tokens, stops, self.eos, raw, reason)


@contextmanager
def attach(model, trace):
    from transformers.generation.stopping_criteria import EosTokenCriteria, MaxLengthCriteria, StoppingCriteriaList
    from transformers.generation.utils import GenerationMixin

    method = model._get_stopping_criteria
    need(method.__func__ is GenerationMixin._get_stopping_criteria, "EXACT_HF_STOPPING_OWNER")
    provider_pin(method, HF_GENERATION)
    provider_pin(StoppingCriteriaList, HF_STOPPING)
    scope = method.__func__.__globals__
    need(all(scope.get(cls.__name__) is cls for cls in (EosTokenCriteria, MaxLengthCriteria, StoppingCriteriaList)),
         "NATIVE_STOPPING_CLASSES_CHANGED")
    signature = inspect.signature(method)

    @wraps(method)
    def instrumented(*args, **kwargs):
        config = signature.bind(*args, **kwargs).arguments["generation_config"]
        return trace.wrap(method(*args, **kwargs), StoppingCriteriaList, EosTokenCriteria, MaxLengthCriteria, config)

    present = "_get_stopping_criteria" in vars(model)
    previous = vars(model).get("_get_stopping_criteria")
    model._get_stopping_criteria = instrumented
    try:
        yield
    finally:
        if present:
            model._get_stopping_criteria = previous
        else:
            del model._get_stopping_criteria
