"""Observe the exact native Swift-rebuilt VizWiz skip path."""
from contextlib import contextmanager
import functools
import inspect
from pathlib import Path

from vlm.runtime.vizwiz_cp4_inputs import LR4, need


class ResumeCursor:
    def __init__(self, binding, rank, initial_loader):
        self.expected = binding["first16_by_rank"][rank]
        self.order = binding["logical_to_physical"]
        self.loader, self.actual_sampler = initial_loader, None
        self.emitted, self.consumed = [], 0
        self.rank = rank

    def watch(self, batches):
        need(self.actual_sampler is not None and self.actual_sampler.curr_seed == 42 and not self.emitted,
             "EXACT_EPOCH0_ONE_REBUILT_VIZWIZ_ITERATOR")
        for item in batches:
            slot = len(self.emitted)
            need(type(item) is list and len(item) == 1 and type(item[0]) is int and 0 <= item[0] < 800
                 and slot < 100 and (slot >= 16 or item[0] == self.expected[slot]["logical"]),
                 "EXACT_RAW_NATIVE_EPOCH0_SKIP_AND_RETAINED_OCCURRENCES")
            self.emitted.append(item[0])
            yield item

    def prepare(self, source_line):
        slot = self.consumed + 12
        need(slot < 16 and slot < len(self.emitted), "EXACT_PREPARED_FORWARD_SLOT_AFTER_NATIVE_SKIP12")
        record = self.expected[slot]
        need(record["logical"] == self.emitted[slot] and record["physical"] == self.order[record["logical"]]
             and record["source_line_SHA256"] == source_line, "EXACT_CONTENT_AND_PHYSICAL_OCCURRENCE_AFTER_SKIP")
        return record

    def forward(self, record):
        need(record == self.prepare(record["source_line_SHA256"]), "EXACT_MATCHED_CURRENT_FORWARD")
        self.consumed += 1


def rebuilt(cursor, loader, fresh, skip_type, shard_type):
    wrapper = fresh.batch_sampler
    raw = wrapper.batch_sampler
    need(fresh is not loader and type(fresh) is type(loader) and fresh.dataset is loader.dataset
         and fresh.num_workers == loader.num_workers == 4 and fresh.in_order is loader.in_order is True
         and len(loader) == 100 and len(fresh) == 88 and type(wrapper) is skip_type and wrapper.skip_batches == 12
         and type(raw) is type(loader.batch_sampler) is shard_type and raw is not loader.batch_sampler
         and len(raw) == 100, "EXACT_NATIVE_NEW_SWIFT_SKIP12_LOADER")
    for sampler in (loader.batch_sampler, raw):
        need((sampler.rank, sampler.world_size, sampler.tp_size, sampler.total_samples, sampler.batch_size,
              sampler.base_seed, sampler.curr_seed) == (cursor.rank, 8, 1, 100, 1, 42, 42)
             and sampler.shuffle is True and sampler.drop_last is sampler.group_by_length is False,
             "EXACT_BASE_AND_REBUILT_NATIVE_SAMPLER_GEOMETRY")
    return raw


def attach_skip(trainer, cursor, source_check, helper_sha):
    import transformers.trainer as hf
    from accelerate.data_loader import SkipBatchSampler, skip_first_batches
    from swift.dataloader.shard import BatchSamplerShard
    from swift.trainers.mixin import DataLoaderMixin

    root = Path("/swift-runtime/site/swift/trainers/mixin.py")
    source_check(trainer.get_train_dataloader, root,
                 "6b6de2e7503ce414cb837961e1355be41a56787ecca502e8570bfcfa36c15ab9", 64818, 64818)
    active = hf.skip_first_batches
    need(trainer.get_train_dataloader.__func__ is DataLoaderMixin.get_train_dataloader
         and inspect.getsourcefile(active) == str(root) and active.__code__.co_firstlineno == 1218,
         "EXACT_LIVE_SWIFT_PATCHED_SKIP_CALLABLE")
    cells = inspect.getclosurevars(active).nonlocals
    need(set(cells) == {"self", "origin_skip_first_batches"} and cells["self"] is trainer
         and cells["origin_skip_first_batches"] is skip_first_batches, "EXACT_PATCHED_SWIFT_CLOSURE_OWNER")
    provider = Path(inspect.getsourcefile(skip_first_batches))
    need(str(provider).startswith("/usr/local/lib/python3.10/dist-packages/accelerate/"),
         "EXACT_LOADED_NATIVE_ACCELERATE_SKIP_LOCATION")
    source_check(skip_first_batches, provider, helper_sha, 256 << 10)
    source_check(SkipBatchSampler.__iter__, provider, helper_sha, 256 << 10)

    @functools.wraps(active)
    def checked(loader, num_batches=0):
        need(loader is cursor.loader and type(num_batches) is int and num_batches == 12
             and cursor.actual_sampler is None and not cursor.emitted, "EXACT_ONCE_ACTUAL_NATIVE_SKIP12_CALL")
        result = active(loader, num_batches)
        cursor.actual_sampler = rebuilt(cursor, loader, result, SkipBatchSampler, BatchSamplerShard)
        return result

    hf.skip_first_batches = checked

    def detach():
        need(hf.skip_first_batches is checked and cursor.actual_sampler is not None and cursor.consumed == 4
             and cursor.emitted[:16] == [row["logical"] for row in cursor.expected],
             "EXACT_OBSERVED_SKIP12_AND_FOUR_FORWARDS")
        hf.skip_first_batches = active

    return detach


def qualify_update(step, counters, rates, gradient, delta):
    import math

    need(step == 4 and len(counters) == 476 and all(x == 4 for x in counters)
         and rates and all(x == LR4 for x in rates), "EXACT_NATIVE_STEP4_AND_LR")
    need(gradient["present"] > 0 and gradient["present"] + gradient["absent"] == 476
         and gradient["finite"] is True and 0 < gradient["l2"] < math.inf
         and delta["parameter_tensors"] == 476 and delta["changed_elements"] > 0 and delta["changed_tensors"] > 0
         and 0 < delta["l2"] < math.inf and 0 < delta["max_abs"] < math.inf,
         "EXACT_POSITIVE_FINITE_GEOMETRY_AND_CHANGED_ADAPTER_STEP4")
