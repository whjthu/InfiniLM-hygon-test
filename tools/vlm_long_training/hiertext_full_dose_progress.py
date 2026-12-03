"""Keep the strict Swift rank-order sampler continuous across the HierText epoch tail."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import struct
import sys
from types import MethodType

sys.path.insert(0, str(Path(__file__).resolve().parent))
from progress import VlmLongProgress, atomic_json, callbacks_map


WORLD, ACCUMULATION, UPDATES, ROWS = 8, 16, 640, 42391
MICROBATCHES = ACCUMULATION * UPDATES
SWIFT_SAMPLER = "ad05502b587d37eb4de7d7cd61f5f652eb7751403320f2b18524d21b7fbd340c"
SWIFT_MIXIN = "6b6de2e7503ce414cb837961e1355be41a56787ecca502e8570bfcfa36c15ab9"


def index_digest(indices):
    return sha256(b"".join(struct.pack(">I", index) for index in indices)).hexdigest()


def append(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def exact_native_indices(sampler):
    """Continue the unchanged per-rank order into the next native epoch before flushing an update."""
    rows = []
    epoch_counts = []
    if (sampler.world_size, sampler.total_samples, sampler.batch_size) != (WORLD, ROWS // WORLD, 1):
        raise ValueError("The paired native sampler changed world size, input length, or microbatch")
    if not sampler.shuffle or sampler.group_by_length:
        raise ValueError("The formal dose requires the original seeded shuffle without length grouping")
    for epoch in range(2):
        sampler.set_epoch(epoch)
        requested = min(sampler.total_samples, MICROBATCHES - len(rows))
        count = 0
        for batch in sampler:
            if not (len(batch) == 1 and 0 <= batch[0] < sampler.total_samples * WORLD):
                raise ValueError("The original sampler produced an ineligible row or batch width")
            rows.append(batch[0])
            count += 1
            if count == requested:
                break
        if count != requested or len(set(rows[-count:])) != count:
            raise ValueError("A native epoch unexpectedly duplicated or omitted rows")
        epoch_counts.append(count)
    if len(rows) != MICROBATCHES or len(rows) % ACCUMULATION:
        raise ValueError("The continuous native plan differs from the approved 640 full global batches")
    return rows, epoch_counts


def bind_loader(trainer, monitor):
    import swift.trainers.mixin as live
    from swift.dataloader import BatchSamplerShard as Native
    import inspect

    for module, pin in ((Native, SWIFT_SAMPLER), (live, SWIFT_MIXIN)):
        if sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest() != pin:
            raise ValueError("The matched training plan requires the actual pilot sampler and loader implementation")
    original_loader = trainer.get_train_dataloader
    original_step = trainer.training_step

    class ContinuousNativeBatches(Native):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            old = Native(*args, **kwargs)
            self.indices, counts = exact_native_indices(old)
            monitor.indices = self.indices
            monitor.plan = {"rank": self.rank, "presentations": len(self.indices), "order_sha256": index_digest(self.indices),
                            "native_epoch_samples": counts, "native_base_seed": self.base_seed}

        def __len__(self):
            return MICROBATCHES

        def __iter__(self):
            for index in self.indices:
                yield [index]

        def set_epoch(self, epoch):
            if epoch != 0:
                raise ValueError("A full 640-step primary arm is one continuous logical epoch")

    def load_training_batches(self, skip_batches=0):
        if skip_batches or live.BatchSamplerShard is not Native:
            raise ValueError("This fresh formal arm does not accept a resume or a replaced native sampler")
        if len(self.train_dataset) != ROWS:
            raise ValueError("The strict prepared training split has an unexpected physical row count")
        live.BatchSamplerShard = ContinuousNativeBatches
        try:
            loader = original_loader(skip_batches=skip_batches)
        finally:
            live.BatchSamplerShard = Native
        if not isinstance(loader.batch_sampler, ContinuousNativeBatches) or len(loader) != MICROBATCHES:
            raise ValueError("Swift did not use the approved continuous map-style loader")
        return loader

    def counted_training_step(self, model, inputs, *args, **kwargs):
        labels = inputs.get("labels")
        if labels is None or labels.ndim != 2 or labels.shape[0] != 1:
            raise ValueError("The original strict microbatch must contain one supervised sample per rank")
        trained = original_step(model, inputs, *args, **kwargs)
        monitor.microbatches += 1
        return trained

    trainer.get_train_dataloader = MethodType(load_training_batches, trainer)
    trainer.training_step = MethodType(counted_training_step, trainer)


class HierTextFullDoseProgress(VlmLongProgress):
    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.microbatches = 0
        self.indices = None
        self.plan = None
        bind_loader(trainer, self)

    def on_train_begin(self, args, state, control, **kwargs):
        import torch.distributed as dist

        if (state.global_step, args.gradient_accumulation_steps, args.world_size, state.max_steps) != (0, ACCUMULATION, WORLD, UPDATES):
            raise ValueError("Formal comparison must start from the original initializer and keep exact update dose")
        if os.environ.get("VLM_VALIDATION_UPDATES") is not None or self.plan is None or not dist.is_initialized():
            raise ValueError("The pilot stop and the formal eight-device distributed sampler cannot coexist")
        control = super().on_train_begin(args, state, control, **kwargs)
        all_plans = [None] * WORLD
        dist.all_gather_object(all_plans, self.plan)
        ordered_plans = sorted(all_plans, key=lambda item: item["rank"])
        if [item["rank"] for item in ordered_plans] != list(range(WORLD)):
            raise ValueError("The batch order was not recorded on all eight ranks")
        initializer = [self.initial if state.is_world_process_zero else None]
        dist.broadcast_object_list(initializer, src=0)
        if initializer[0] != os.environ["HIERTEXT_ORIGINAL_ADAPTER_INITIAL_SHA256"]:
            raise ValueError("The formal experiment did not start from the same original LoRA initializer")
        if state.is_world_process_zero:
            doc = {"logical_epoch": 1, "native_sampler_eligible_rows": ROWS // WORLD * WORLD,
                   "native_sampler_tail_rows_excluded": ROWS % WORLD, "candidate_rows": ROWS,
                   "presentations_per_rank": MICROBATCHES, "horizon": state.max_steps,
                   "update_batch": WORLD * ACCUMULATION, "data_seed": args.data_seed,
                   "warmup_steps": args.get_warmup_steps(state.max_steps),
                   "scheduler": getattr(args.lr_scheduler_type, "value", args.lr_scheduler_type),
                   "rank_plans": ordered_plans, "initial_adapter_sha256": self.initial}
            atomic_json(Path(os.environ["TRAINING_FLOW_DIR"]) / "formal-dose-sampler.json", doc)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        import torch.distributed as dist

        expected = state.global_step * ACCUMULATION
        if self.microbatches != expected:
            raise ValueError(f"Step {state.global_step} consumed {self.microbatches} microbatches, expected {expected}")
        rank_batch = index_digest(self.indices[expected - ACCUMULATION:expected])
        actual = [None] * WORLD
        dist.all_gather_object(actual, {"samples": ACCUMULATION, "order_sha256": rank_batch})
        if state.is_world_process_zero:
            append(Path(os.environ["TRAINING_FLOW_DIR"]) / "exposures.jsonl",
                   {"global_step": state.global_step, "actual_samples": sum(item["samples"] for item in actual),
                    "cumulative_presentations": WORLD * expected, "rank_batches": actual})
        return super().on_step_end(args, state, control, **kwargs)

    def on_log(self, args, state, control, logs=None, **kwargs):
        import torch.distributed as dist

        if not logs:
            return control
        values = {name: float(logs[name]) for name in ("loss", "eval_loss", "grad_norm", "learning_rate") if name in logs}
        invalid = [name for name, value in values.items() if not isfinite(value)]
        if state.is_world_process_zero:
            run = Path(os.environ["TRAINING_FLOW_DIR"])
            stamp = datetime.now(timezone.utc).isoformat()
            append(run / "loss.jsonl", {"global_step": state.global_step, "wall_time_utc": stamp,
                                      **{key: val for key, val in values.items() if isfinite(val)}})
            if invalid:
                atomic_json(run / "stop.json", {"global_step": state.global_step, "reason": "nonfinite_" + invalid[0], "utc": stamp})
        reason = [invalid if state.is_world_process_zero else None]
        dist.broadcast_object_list(reason, src=0)
        if reason[0]:
            control.should_training_stop = True
            control.should_save = False
        return control

    def on_train_end(self, args, state, control, **kwargs):
        control = super().on_train_end(args, state, control, **kwargs)
        if state.global_step != UPDATES or self.microbatches != MICROBATCHES:
            raise RuntimeError("The stream ended before the approved 640 complete updates")
        return control


callbacks_map["hiertext_full_dose"] = HierTextFullDoseProgress
