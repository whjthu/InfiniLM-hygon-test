"""Wire real Swift prepare/forward and AdamW witnesses onto the VizWiz callback."""
from hashlib import sha256
import inspect
import math
from pathlib import Path

from vlm.runtime.first_update_audit import fingerprint, parameter_delta
from vlm.runtime.first_update_capture import cpu
from vlm.runtime.gemma_vizwiz_two_updates_inputs import identify
from vlm.runtime.resume_cursor import read_pinned_json
from vlm.runtime.vizwiz3_contract import Cursor, LOADER, MIXIN, SEQ, SHARD, SWIFT, need, qualify_step
from vlm.runtime.vizwiz3_alignment import alignment, digest, positions


def source(fn, sha, location=None):
    f = Path(inspect.getsourcefile(fn)).resolve(strict=True)
    need((location is None or f == location) and f.stat().st_size <= 512 << 10
         and sha256(f.read_bytes()).hexdigest() == sha, "EXACT_LIVE_PRODUCTION_PROVIDER_BYTES")
    return f


def live_arrow(dataset, Dataset):
    while type(dataset) is not Dataset:
        cls = type(dataset)
        need(cls.__name__ == "LazyLLMDataset" and cls.__module__.startswith("swift.dataset.")
             and type(dataset.dataset) is Dataset, "EXACT_SWIFT_ARROW_WRAPPER")
        dataset = dataset.dataset
    table = dataset._data.table
    indices = dataset._indices.table
    need(table.num_rows == len(dataset) == 800 and indices.column_names == ["indices"],
         "EXACT_LIVE_FULL_ARROW_TABLE")
    return indices.column("indices").to_pylist()


def tensor_identity(torch, batch):
    need(all(isinstance(batch[name], torch.Tensor) for name in ("input_ids", "labels", "pixel_values")),
         "EXACT_TEXT_LABEL_IMAGE_TENSOR_SCHEMA")
    text, labels = (batch[key].detach().cpu().contiguous() for key in ("input_ids", "labels"))
    pixels = batch["pixel_values"].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    need(text.ndim == labels.ndim == 2 and text.shape[0] == labels.shape[0] == 1
         and text.dtype == labels.dtype == torch.int64 and 1 < text.shape[1] <= 512,
         "EXACT_BS1_512_CAPPED_SWIFT_OPERANDS")
    return fingerprint(dict(input_ids=text, pixel_values=pixels))["SHA256"], labels[0].tolist()


class Observer:
    def __init__(self, callback, args, loader, config, torch):
        from accelerate.optimizer import AcceleratedOptimizer
        from datasets import Dataset
        from swift.dataloader.shard import BatchSamplerShard, DataLoaderShard
        from torch.utils.data import DataLoader

        self.cb, self.torch = callback, torch
        self.pending, self.step_pending = None, None
        self.three = []
        self.named = {name: value for name, value in callback.model.named_parameters() if value.requires_grad}
        self.trainer = callback.trainer
        self.prepare = self.trainer._prepare_inputs
        root = Path(SWIFT)
        source(self.prepare, SEQ, root / "trainers/seq2seq_trainer.py")
        source(self.trainer.get_use_logits_to_keep, MIXIN, root / "trainers/mixin.py")
        source(self.trainer.prepare_logits_to_keep, MIXIN, root / "trainers/mixin.py")
        need("_prepare_inputs" not in self.trainer.__dict__ and type(loader) is DataLoaderShard
             and loader.num_workers == 4 and loader.in_order is True and args.dataloader_num_workers == 4
             and args.max_steps == 25 and args.warmup_ratio == .03 and not args.warmup_steps
             and args.gradient_accumulation_steps == 4 and args.per_device_train_batch_size == 1
             and args.bf16 is True and args.padding_free is False and args.use_logits_to_keep in (True, None)
             and self.trainer.template.sequence_parallel_size == 1,
             "EXACT_LIVE_VIZWIZ_SWIFT_8X1_GA4_NOMINAL25")
        source(DataLoader, LOADER)
        self.sampler = loader.batch_sampler
        need(type(self.sampler) is BatchSamplerShard and len(loader) == len(self.sampler) == 100
             and (self.sampler.rank, self.sampler.world_size, self.sampler.tp_size, self.sampler.total_samples,
                  self.sampler.batch_size, self.sampler.base_seed, self.sampler.curr_seed) ==
                 (callback.rank, 8, 1, 100, 1, 42, 42)
             and self.sampler.shuffle is True and self.sampler.drop_last is self.sampler.group_by_length is False,
             "EXACT_REAL_VIZWIZ_BATCH_SAMPLER")
        self.original_iter = BatchSamplerShard.__iter__
        source(self.original_iter, SHARD, root / "dataloader/shard.py")
        proof = read_pinned_json(Path(config["vizwiz_native_arrow"]), config["vizwiz_native_arrow_SHA256"],
                                 maximum_bytes=160000)
        lineage = read_pinned_json(Path(config["vizwiz_lineage"]), config["vizwiz_lineage_SHA256"],
                                   maximum_bytes=100000)
        self.cursor = Cursor(proof, lineage, callback.rank)
        need(live_arrow(loader.dataset, Dataset) == self.cursor.order, "EXACT_LIVE_ARROW_PHYSICAL_MAPPING")
        opt = self.trainer.optimizer
        self.optimizer = opt.optimizer if type(opt) is AcceleratedOptimizer else opt
        ids = [id(p) for g in self.optimizer.param_groups for p in g["params"]]
        need(type(self.optimizer) is torch.optim.AdamW and not self.optimizer.state
             and len(ids) == len(set(ids)) == len(self.named) == 476
             and set(ids) == {id(p) for p in self.named.values()}, "EXACT_NATIVE_OPTIMIZER_ADAPTER_IDENTITY")

        def watching(instance):
            iterator = self.original_iter(instance)
            return self.cursor.watch(iterator) if instance is self.sampler else iterator

        self.watching = watching
        BatchSamplerShard.__iter__ = watching
        self.trainer._prepare_inputs = self.before_prepare
        self.opt_hooks = (self.optimizer.register_step_pre_hook(self.optimizer_before),
                          self.optimizer.register_step_post_hook(self.optimizer_after))

    def before_prepare(self, batch):
        need(self.pending is None and len(self.cb.inputs) == len(self.cb.outputs), "ONE_PREPARE_PER_ACTUAL_FORWARD")
        source_line = identify(batch, self.cb.source_index)
        where = self.cursor.prepare(source_line)
        content, full = tensor_identity(self.torch, batch)
        need(len(full) == batch["input_ids"].shape[1], "EXACT_FULL_COLLATED_LABELS_BEFORE_NATIVE_SELECTION")
        prepared = self.prepare(batch)
        actual, selected = tensor_identity(self.torch, prepared)
        kind, value = self.select(prepared)
        result = alignment(full, selected, positions(value, len(full)), mode=kind)
        result.update(full_collated_labels_SHA256=digest(full), selected_forward_labels_SHA256=digest(selected),
                      full_text_and_bf16_image_SHA256=content)
        need(content == actual, "EXACT_SAME_TEXT_MEDIA_PREPARE_AND_FORWARD")
        self.pending = (where, content, selected, kind, value, result)
        return prepared

    def select(self, batch):
        if "logits_to_keep" not in batch:
            return "no_compression", 0
        value = batch["logits_to_keep"]
        if isinstance(value, self.torch.Tensor):
            need(value.ndim == 1 and value.dtype == self.torch.bool, "EXACT_NATIVE_BS1_KEEP_MASK")
            return "native_mask", value.detach().cpu().tolist()
        need(type(value) is int and value > 0, "EXACT_NATIVE_KEEP_SUFFIX")
        return "native_suffix", value

    def forward(self, argv, batch):
        need(not argv and self.pending is not None, "EXACT_MATCHED_NATIVE_FORWARD_ARGUMENTS")
        where, content, selected, kind, value, result = self.pending
        actual, labels = tensor_identity(self.torch, batch)
        need(actual == content and labels == selected and self.select(batch) == (kind, value),
             "EXACT_PREPARED_VALUES_AT_MODEL_FORWARD")
        self.cursor.forward(where)
        self.pending = None
        return {**where, "selector_mode": kind, **result}

    def optimizer_before(self, optimizer, _args, _kwargs):
        self.cb.check_time()
        step = len(self.three) + 1
        need(optimizer is self.optimizer and self.step_pending is None and self.pending is None
             and step in (1, 2, 3) and self.trainer.state.global_step == step-1
             and self.cursor.consumed == len(self.cb.inputs) == len(self.cb.outputs) == step*4,
             "EXACT_NATIVE_ADAMW_PRE_BOUNDARY")
        rates = [float(group["lr"]) for group in optimizer.param_groups]
        need(all(row["optimizer_learning_rates"] == rates for row in self.cb.inputs[-4:]),
             "OPTIMIZER_STEP_LR_EQUALS_ALL_FOUR_FORWARD_WITNESSES")
        norms = []
        for parameter in self.named.values():
            if parameter.grad is not None:
                gradient = parameter.grad.detach()
                norms.append(gradient.float().norm())
        norms = self.torch.stack(norms).detach().cpu().tolist() if norms else []
        gradient = dict(present=len(norms), absent=476-len(norms), l2=math.hypot(*norms),
                        finite=all(math.isfinite(value) for value in norms))
        base = cpu(self.named)
        self.step_pending = (step, rates, gradient, base)
        self.cb.write(f"optimizer-step-{step}-before.json", dict(global_step=step, learning_rates=rates,
                     gradient=gradient, parameters_SHA256=fingerprint(base)["SHA256"]))

    def optimizer_after(self, optimizer, _args, _kwargs):
        need(optimizer is self.optimizer and self.step_pending is not None, "EXACT_NATIVE_ADAMW_POST_BOUNDARY")
        step, rates, gradient, before = self.step_pending
        self.step_pending = None
        after = cpu(self.named)
        counters = [float(optimizer.state[param]["step"].item()) for param in self.named.values()]
        delta = parameter_delta(before, after)
        evidence = dict(global_step=step, counters=counters, learning_rates=rates, gradient=gradient, delta=delta,
                        parameters_before_SHA256=fingerprint(before)["SHA256"],
                        parameters_after_SHA256=fingerprint(after)["SHA256"])
        self.cb.write(f"optimizer-step-{step}-after.json", evidence)
        qualify_step(step, counters, rates, gradient, delta)
        need((evidence["parameters_before_SHA256"] != evidence["parameters_after_SHA256"]) == (step > 1),
             "EXACT_NATIVE_PARAMETER_FINGERPRINT_CHANGE")
        self.three.append(evidence)

    def detach(self):
        cls = type(self.sampler)
        need(cls.__iter__ is self.watching and self.trainer._prepare_inputs == self.before_prepare,
             "EXACT_OWNED_WITNESS_HOOKS")
        cls.__iter__ = self.original_iter
        del self.trainer._prepare_inputs
        for handle in self.opt_hooks:
            handle.remove()
