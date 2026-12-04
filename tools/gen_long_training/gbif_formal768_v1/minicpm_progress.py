"""Trace each actual ordered GBIF triplet through native Swift training."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from continuous_sft_batches import bind_continuous_loader
from formal_exposures import ACCUMULATION, NATIVE_EPOCH_COUNTS, ROWS, TRAIN_SHA, UPDATES, WORLD, key
from minicpm_pilot_progress import MiniCPMProgress, callbacks_map
from scope import read_pinned, triplet_key


def write_once(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True)
        stream.write("\n")


class GBIFProgress(MiniCPMProgress):
    def on_init_end(self, args, state, control, **kwargs):
        self.pilot = None
        self.settings = json.loads(os.environ["MINICPM_FORMAL_GBIF"])
        self.plan, self.indices, self.microbatches = None, None, 0
        self.current = []
        trainer = self.trainer
        bind_continuous_loader(trainer, self, rows=ROWS, world=WORLD, accumulation=ACCUMULATION, updates=UPDATES)
        encode = trainer.train_dataset.encode_func
        collate = trainer.data_collator
        train_step = trainer.training_step
        identity = "_gbif_triplet_sha"

        def identified_encode(row, **options):
            return {**encode(row, **options), identity: bytes.fromhex(key(row))}

        def identified_collate(rows, *args, **kwargs):
            import torch

            triplets = [list(row.pop(identity)) for row in rows]
            batch = collate(rows, *args, **kwargs)
            batch[identity] = torch.tensor(triplets, dtype=torch.uint8)
            return batch

        def identified_step(model, inputs, *args, **kwargs):
            observed, = inputs.pop(identity).tolist()
            sequence_index = self.indices[self.microbatches]
            triplet = bytes(observed).hex()
            if self.ordered_triplets[sequence_index] != triplet:
                raise ValueError("A native mini-batch did not match its exact inspected row order")
            result = train_step(model, inputs, *args, **kwargs)
            self.current.append(triplet)
            return result

        trainer.train_dataset.encode_func = identified_encode
        trainer.data_collator = identified_collate
        trainer.training_step = identified_step
        return control

    def on_train_begin(self, args, state, control, **kwargs):
        import torch.distributed as dist

        sampler = read_pinned(Path(self.settings["sampler"]), self.settings["sampler_sha256"])
        observed = (state.global_step, state.max_steps, args.world_size, args.gradient_accumulation_steps,
                    args.per_device_train_batch_size, args.get_warmup_steps(UPDATES),
                    args.learning_rate, getattr(args.lr_scheduler_type, "value", args.lr_scheduler_type))
        if (observed != (0, UPDATES, WORLD, ACCUMULATION, 1, 5, 2e-5, "cosine")
                or not dist.is_initialized() or self.plan is None or self.plan["native_epoch_samples"] != NATIVE_EPOCH_COUNTS):
            raise ValueError("The initial MiniCPM rank schedule differs from the approved 768×32 experiment")
        if (self.plan["rank"] != args.process_index or
                self.plan["order_sha256"] != sampler["rank_order_sha256"][self.plan["rank"]]):
            raise ValueError("The actual rank sampler differs from the pinned zero-DCU native proof")
        raw = Path(self.settings["train"]).read_bytes()
        if sha256(raw).hexdigest() != TRAIN_SHA:
            raise ValueError("The actual supervised manifest changed")
        approved = {key(json.loads(line)) for line in raw.splitlines()}
        self.ordered_triplets = [key(row) for row in self.trainer.train_dataset.dataset]
        if len(approved) != ROWS or len(self.ordered_triplets) != ROWS or set(self.ordered_triplets) != approved:
            raise ValueError("Native preprocessing did not retain all and only the 4,808 authorized triplets")
        self.trace = Path(os.environ["TRAINING_FLOW_DIR"]) / f"formal-exposures-rank{args.process_index}.jsonl"
        self.trace.touch(exist_ok=False)
        write_once(self.trace.with_suffix(".plan.json"), {**self.plan, "train_sha256": TRAIN_SHA})
        return super().on_train_begin(args, state, control, **kwargs)

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if not 1 <= step <= UPDATES or self.microbatches != step * ACCUMULATION or len(self.current) != ACCUMULATION:
            raise ValueError("Native optimization attempted a partial or undeclared four-microbatch update")
        indices = self.indices[(step-1)*ACCUMULATION:step*ACCUMULATION]
        with self.trace.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"update": step, "indices": indices, "triplets": self.current},
                                    sort_keys=True, separators=(",", ":")) + "\n")
        self.current = []
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if state.global_step != UPDATES or self.microbatches != UPDATES * ACCUMULATION:
            raise ValueError("The actual rank closed before the fixed 768-update dose")
        return super().on_train_end(args, state, control, **kwargs)


callbacks_map["minicpm_long_progress"] = GBIFProgress
