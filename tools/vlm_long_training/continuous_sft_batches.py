"""Continue the frozen Swift sample order across native epoch boundaries."""

from hashlib import sha256
import json
import os
from pathlib import Path
import struct
from types import MethodType


SAMPLER_SHA256 = "ad05502b587d37eb4de7d7cd61f5f652eb7751403320f2b18524d21b7fbd340c"
LOADER_SHA256 = "6b6de2e7503ce414cb837961e1355be41a56787ecca502e8570bfcfa36c15ab9"


def index_digest(indices):
    return sha256(b"".join(struct.pack(">I", index) for index in indices)).hexdigest()


def continuous_indices(sampler, *, rows, world, accumulation, updates):
    per_epoch = rows // world
    required = updates * accumulation
    if (sampler.world_size, sampler.total_samples, sampler.batch_size) != (world, per_epoch, 1):
        raise ValueError("The installed sampler changed the frozen rows, world size or microbatch width")
    if not sampler.shuffle or sampler.group_by_length or min(per_epoch, required, accumulation) < 1:
        raise ValueError("Expected a nonempty, seeded shuffle without length grouping")

    indices, counts = [], []
    while len(indices) < required:
        sampler.set_epoch(len(counts))
        requested = min(per_epoch, required - len(indices))
        epoch = []
        for batch in sampler:
            if len(batch) != 1 or not 0 <= batch[0] < per_epoch * world:
                raise ValueError("The native sampler produced an invalid row or microbatch width")
            epoch.append(batch[0])
            if len(epoch) == requested:
                break
        if len(epoch) != requested or len(set(epoch)) != requested:
            raise ValueError("The native epoch omitted or duplicated a row")
        indices.extend(epoch)
        counts.append(requested)
    return indices, counts


def bind_continuous_loader(trainer, monitor, *, rows, world, accumulation, updates):
    import inspect
    from swift.dataloader import BatchSamplerShard
    import swift.trainers.mixin as live

    for component, expected in ((BatchSamplerShard, SAMPLER_SHA256), (live, LOADER_SHA256)):
        if sha256(Path(inspect.getfile(component)).read_bytes()).hexdigest() != expected:
            raise ValueError("The native Swift sampler or loader differs from the pinned source")
    original_loader = trainer.get_train_dataloader
    original_step = trainer.training_step
    sample_target = updates * accumulation

    class ContinuousBatches(BatchSamplerShard):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            native = BatchSamplerShard(*args, **kwargs)
            self.indices, counts = continuous_indices(
                native, rows=rows, world=world, accumulation=accumulation, updates=updates)
            monitor.indices = self.indices
            monitor.plan = {"rank": self.rank, "native_base_seed": self.base_seed,
                            "native_epoch_samples": counts, "order_sha256": index_digest(self.indices)}

        def __len__(self):
            return sample_target

        def __iter__(self):
            for index in self.indices:
                yield [index]

        def set_epoch(self, epoch):
            if epoch != 0:
                raise ValueError("The approved schedule has one continuous logical epoch")

    def load_training_batches(self, skip_batches=0):
        if skip_batches or live.BatchSamplerShard is not BatchSamplerShard:
            raise ValueError("The frozen continuous sampler requires a fresh run and the native Swift loader")
        if len(self.train_dataset) != rows:
            raise ValueError("Swift dropped or added a row during preprocessing")
        live.BatchSamplerShard = ContinuousBatches
        try:
            loader = original_loader(skip_batches=skip_batches)
        finally:
            live.BatchSamplerShard = BatchSamplerShard
        if not isinstance(loader.batch_sampler, ContinuousBatches) or len(loader) != sample_target:
            raise ValueError("Swift did not use the full continuous batch stream")
        return loader

    def counted_training_step(self, model, inputs, *args, **kwargs):
        labels = inputs.get("labels")
        if labels is None or labels.ndim != 2 or labels.shape[0] != 1:
            raise ValueError("A rank did not receive exactly one supervised row")
        result = original_step(model, inputs, *args, **kwargs)
        monitor.microbatches += 1
        return result

    trainer.get_train_dataloader = MethodType(load_training_batches, trainer)
    trainer.training_step = MethodType(counted_training_step, trainer)


def append_receipt(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
