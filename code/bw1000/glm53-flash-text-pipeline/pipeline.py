"""Distributed BF16 text provider for the InfiniLM serving process."""

from datetime import datetime, timezone
from contextvars import ContextVar
from functools import wraps
from inspect import unwrap
import json
import os
from pathlib import Path
from secrets import randbits
from threading import Lock
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.models.glm5_next import modeling_glm5_next as flash_model
from transformers.models.glm5_next.modeling_glm5_next import (
    Glm5NextTextDecoderLayer, Glm5NextTextHyperHead, Glm5NextTextRMSNorm,
)

from checkpoint import Copy, TEXT, layer_plan, load_config, parameters, read_index, split_layers, stream_weights


REFERENCE_CONV_CONTEXT = 8192
use_reference_causal_conv = ContextVar("use_reference_causal_conv", default=False)


def guarded_causal_conv(current):
    reference = unwrap(current)

    @wraps(current)
    def dispatch(*args, **kwargs):
        implementation = reference if use_reference_causal_conv.get() else current
        return implementation(*args, **kwargs)

    return dispatch


flash_model.causal_conv1d_fn = guarded_causal_conv(flash_model.causal_conv1d_fn)


class Timeline:
    def __init__(self, path, rank):
        self.rank = rank
        self.stream = path.open("a", encoding="utf-8", buffering=1)
        self.lock = Lock()

    def record(self, event, **values):
        with self.lock:
            row = {"event": event, "rank": self.rank, "mono_ns": time.monotonic_ns(),
                   "utc": datetime.now(timezone.utc).isoformat(), **values}
            self.stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def startup_ready(directory, rank, world, trace, timeout_seconds=2160):
    """Wait for local weight loading and warmup outside the Gloo timeout window."""
    markers = [directory / f"startup-{trace.startup_id:016x}-{peer:02d}.ready" for peer in range(world)]
    markers[rank].touch(exist_ok=False)
    trace.record("communication_ready_wait_enter")
    remaining = set(range(world))
    deadline = time.monotonic() + timeout_seconds
    while remaining:
        remaining = {peer for peer in remaining if not markers[peer].is_file()}
        if not remaining:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Stages still loading or warming up: {sorted(remaining)}")
        time.sleep(0.5)
    dist.barrier()
    trace.record("communication_ready_wait_return")


def single_token_experts(experts, hidden, indices, weights):
    """Run the same expert order with one route readback on the decode fast path."""
    output = torch.zeros_like(hidden)
    route = indices[0].tolist()
    for slot, expert in sorted(enumerate(route), key=lambda entry: entry[1]):
        if expert == experts.num_experts:
            continue
        intermediate = experts._apply_gate(F.linear(hidden, experts.gate_up_proj[expert]))
        result = F.linear(intermediate, experts.down_proj[expert]) * weights[:, slot:slot + 1]
        output.add_(result.to(output.dtype))
    return output


class Stage(nn.Module):
    def __init__(self, config, indices, first, last, construction_device):
        super().__init__()
        self.config = config
        self.indices = indices
        self.first = first
        self.last = last
        with torch.device(construction_device):
            self.layers = nn.ModuleList(Glm5NextTextDecoderLayer(config, index) for index in indices)
            if first:
                self.embed = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
            if last:
                self.hc_head = Glm5NextTextHyperHead()
                self.norm = Glm5NextTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
                self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.cache = None
        self.seen = 0
        self.single_token_moe = False
        self.profile_intervals = None
        for layer in self.layers:
            experts = getattr(layer.mlp, "experts", None)
            if experts is not None:
                self.install_expert_dispatch(experts)

    def install_expert_dispatch(self, experts):
        eager = experts.forward

        def dispatch(hidden, indices, weights):
            if self.single_token_moe and hidden.shape[0] == 1:
                return single_token_experts(experts, hidden, indices, weights)
            return eager(hidden, indices, weights)

        experts.forward = dispatch

    def profile_submodules(self):
        def attach(module, layer_index, name):
            pending = []

            def enter(_module, _inputs):
                if self.profile_intervals is not None:
                    start = torch.cuda.Event(enable_timing=True)
                    start.record()
                    pending.append(start)

            def exit_(_module, _inputs, _result):
                if self.profile_intervals is not None:
                    end = torch.cuda.Event(enable_timing=True)
                    end.record()
                    self.profile_intervals.append((layer_index, name, pending.pop(), end))

            module.register_forward_pre_hook(enter)
            module.register_forward_hook(exit_)

        for index, layer in zip(self.indices, self.layers):
            attach(layer.self_attn, index, "attention")
            attach(layer.mlp, index, "mlp")
            if hasattr(layer.mlp, "experts"):
                attach(layer.mlp.experts, index, "routed_experts")

    def load(self, directory, weight_map, device, trace=None):
        assignments = [(layer, layer_plan(f"{TEXT}layers.{index}.", parameters(layer), weight_map, self.config))
                       for index, layer in zip(self.indices, self.layers)]
        if self.first:
            assignments.append((self.embed, [Copy(f"{TEXT}embed_tokens.weight", "weight")]))
        if self.last:
            assignments.extend([(self.norm, [Copy(f"{TEXT}norm.weight", "weight")]),
                                (self.lm_head, [Copy("lm_head.weight", "weight")])])
        def progress(shard, count, total):
            trace.record("weight_shard_return", shard=shard, bytes=count, cumulative_bytes=total)

        result = stream_weights(directory, weight_map, assignments, device, progress if trace is not None else None)
        for name, target in parameters(self).items():
            if target.device != device:
                raise RuntimeError(f"{name} remained on {target.device}")
        self.eval()
        return result

    def reset(self):
        self.cache = DynamicCache(config=self.config)
        self.seen = 0

    def transform(self, input_tensor, start, trace=None, call=None, device_intervals=None):
        if start == 0:
            self.reset()
        if self.cache is None or start != self.seen:
            raise ValueError(f"Cache position {self.seen}, received {start}")
        if self.first:
            embedding = self.embed(input_tensor)
            hidden = embedding.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()
        else:
            hidden = input_tensor
        length = hidden.shape[1]
        position = torch.arange(start, start + length, device=hidden.device).unsqueeze(0)
        valid = torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
        previous = None
        for index, layer in zip(self.indices, self.layers):
            if trace is not None:
                trace.record("layer_submit_start", layer=index, call=call, position=start, length=length)
            if device_intervals is not None:
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
            hidden, previous = layer(hidden, attention_mask=valid, position_ids=position,
                                     position_embeddings=None, past_key_values=self.cache,
                                     use_cache=True, prev_topk_indices=previous)
            if device_intervals is not None:
                end.record()
                device_intervals.append((index, begin, end))
            if trace is not None:
                trace.record("layer_submit_end", layer=index, call=call, position=start, length=length)
        self.seen += length
        if self.last:
            hidden = self.norm(self.hc_head(hidden[:, -1:]))
            return self.lm_head(hidden).float()[0, 0]
        return hidden


class Pipeline:
    def __init__(self, directory, rank, world_size, device, timeline, *, profile_submodules=False):
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.timeline = timeline
        self.call = 0
        cfg = load_config(directory)
        self.cfg = cfg.text_config
        self.eos = set(self.cfg.eos_token_id if isinstance(self.cfg.eos_token_id, list) else [self.cfg.eos_token_id])
        indices = split_layers(self.cfg.num_hidden_layers, world_size, rank)
        self.stage = Stage(self.cfg, indices, rank == 0, rank == world_size - 1, "meta")
        if profile_submodules:
            self.stage.profile_submodules()
        if device.type == "cuda":
            prop = torch.cuda.get_device_properties(device)
            timeline.record("device", name=prop.name, memory_bytes=prop.total_memory,
                            compute_units=prop.multi_processor_count, arch=getattr(prop, "gcnArchName", None),
                            torch=torch.__version__, hip=torch.version.hip)
        timeline.record("weights_enter", layers=list(indices), device=str(device))
        loaded = self.stage.load(directory, read_index(directory), device, timeline)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            loaded["device_allocated_bytes"] = torch.cuda.memory_allocated(device)
        timeline.record("weights_return", **loaded)

    @torch.inference_mode()
    def warmup(self, lengths):
        """Compile the local stage concurrently with the other stages."""
        for length in dict.fromkeys(lengths):
            self.timeline.record("warmup_enter", length=length)
            if self.rank == 0:
                prompt = torch.zeros((1, length), dtype=torch.long, device=self.device)
                next_token = torch.zeros((1, 1), dtype=torch.long, device=self.device)
            else:
                shape = (1, length, self.cfg.hc_mult, self.cfg.hidden_size)
                prompt = torch.zeros(shape, dtype=torch.bfloat16, device=self.device)
                next_token = prompt[:, :1].contiguous()
            self.stage.transform(prompt, 0)
            self.stage.transform(next_token, length)
            torch.cuda.synchronize(self.device)
            self.stage.reset()
            self.timeline.record("warmup_return", length=length)

    @torch.inference_mode()
    def exchange(self, ids=None, start=0, *, close=False, prefill=False, direct_return=False,
                 single_token_moe=False, profile_submodules=False):
        """Issue a step from rank zero, or receive the next step on a worker."""
        header = torch.zeros(6, dtype=torch.long)
        if self.rank == 0:
            if not close and not ids:
                raise ValueError("A Flash step requires at least one token")
            header[:] = torch.tensor([-1 if close else len(ids), start, prefill, direct_return, single_token_moe,
                                      profile_submodules])
        if self.world_size > 1:
            dist.broadcast(header, 0)
        length, start, prefill, direct_return, single_token_moe, profile_submodules = header.tolist()
        if length == -1:
            return None
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        self.call += 1
        phase = "prefill" if prefill or start == 0 else "decode"
        reference_conv = phase == "prefill" and length > 1 and start + length > REFERENCE_CONV_CONTEXT
        self.timeline.record("step_enter", call=self.call, phase=phase, position=start, length=length,
                             reference_causal_conv=reference_conv)
        if self.rank == 0:
            inputs = torch.tensor([ids], dtype=torch.long, device=self.device)
        else:
            carrier = torch.empty((1, length, self.cfg.hc_mult, self.cfg.hidden_size * 2), dtype=torch.uint8)
            self.timeline.record("boundary_recv_enter", call=self.call, bytes=carrier.nbytes)
            dist.recv(carrier, self.rank - 1)
            self.timeline.record("boundary_recv", call=self.call, bytes=carrier.nbytes)
            inputs = carrier.view(torch.bfloat16).to(self.device)
            self.timeline.record("boundary_upload_submit", call=self.call)
        device_intervals = [] if self.device.type == "cuda" else None
        submodule_intervals = [] if profile_submodules and device_intervals is not None else None
        self.stage.profile_intervals = submodule_intervals
        self.stage.single_token_moe = bool(single_token_moe and phase == "decode")
        conv_dispatch = use_reference_causal_conv.set(reference_conv)
        try:
            output = self.stage.transform(inputs, start, self.timeline, self.call, device_intervals)
        finally:
            use_reference_causal_conv.reset(conv_dispatch)
            self.stage.profile_intervals = None
        self.timeline.record("stage_submit_return", call=self.call)
        answer = torch.zeros(1, dtype=torch.int64)
        if self.rank + 1 == self.world_size:
            if torch.isfinite(output).all().item():
                answer[0] = output.argmax().item()
            else:
                answer[0] = -1
        else:
            if output.dtype != torch.bfloat16:
                raise ValueError(f"Expected BF16 pipeline boundary, got {output.dtype}")
            carrier = output.contiguous().cpu().view(torch.uint8)
            self.timeline.record("boundary_send_enter", call=self.call, bytes=carrier.nbytes)
            dist.send(carrier, self.rank + 1)
            self.timeline.record("boundary_send_return", call=self.call)
        for index, begin, end in device_intervals or ():
            self.timeline.record("layer_device_elapsed", layer=index, call=self.call, phase=phase,
                                 milliseconds=begin.elapsed_time(end))
        for index, name, begin, end in submodule_intervals or ():
            self.timeline.record("submodule_device_elapsed", layer=index, name=name, call=self.call, phase=phase,
                                 milliseconds=begin.elapsed_time(end))
        if self.world_size > 1:
            self.timeline.record("token_return_enter", call=self.call, direct=bool(direct_return))
            if not direct_return:
                dist.broadcast(answer, self.world_size - 1)
            elif self.rank == self.world_size - 1:
                dist.send(answer, 0)
            elif self.rank == 0:
                dist.recv(answer, self.world_size - 1)
            self.timeline.record("token_return_exit", call=self.call, direct=bool(direct_return))
        token = answer.item()
        if token < 0 and (self.rank == 0 or not direct_return):
            raise RuntimeError("Flash produced non-finite logits")
        self.timeline.record("step_return", call=self.call, phase=phase, token=token)
        if reference_conv and self.device.type == "cuda":
            self.timeline.record("long_prefill_memory", call=self.call, position=start, length=length,
                                 peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                                 peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
        return token

    def worker(self):
        while self.exchange() is not None:
            pass


def rendezvous(output):
    from datetime import timedelta

    torch.set_num_threads(2)
    rank, world, local = (int(os.environ[key]) for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    dist.init_process_group("gloo", timeout=timedelta(minutes=12))
    startup_id = torch.tensor([randbits(62) if rank == 0 else 0], dtype=torch.long)
    dist.broadcast(startup_id, src=0)
    trace = Timeline(Path(output) / f"rank-{rank:02d}.jsonl", rank)
    trace.startup_id = startup_id.item()
    return rank, world, device, trace
