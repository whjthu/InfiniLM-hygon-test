"""Gemma GSM8K fixed 384×128 recipe and per-update dose verification."""

import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from continuous_sft_batches import append_receipt, bind_continuous_loader, index_digest
from progress import VlmLongProgress, atomic_json, callbacks_map


ROWS, WORLD, ACCUMULATION, UPDATES = 6961, 16, 8, 384
INITIAL = "0ae0d4f807c59c87897fe9d5ddeb70686fa7f82e05e6307aa0d5eed671d023af"


class GemmaGsm8kFullDoseProgress(VlmLongProgress):
    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.indices = self.plan = None
        self.microbatches = 0
        bind_continuous_loader(trainer, self, rows=ROWS, world=WORLD, accumulation=ACCUMULATION, updates=UPDATES)

    def on_train_begin(self, args, state, control, **kwargs):
        import torch.distributed as dist

        scheduler = getattr(args.lr_scheduler_type, "value", args.lr_scheduler_type)
        observed = (state.global_step, args.world_size, args.gradient_accumulation_steps,
                    state.max_steps, scheduler, args.get_warmup_steps(UPDATES), args.learning_rate)
        if observed != (0, WORLD, ACCUMULATION, UPDATES, "cosine", 12, 5e-5):
            raise ValueError("The actual optimizer schedule differs from the two-update qualification")
        if self.plan is None or not dist.is_initialized():
            raise ValueError("The distributed Swift loader has no sampler receipt")
        control = super().on_train_begin(args, state, control, **kwargs)
        plans = [None] * WORLD
        dist.all_gather_object(plans, self.plan)
        plans.sort(key=lambda item: item["rank"])
        if [item["rank"] for item in plans] != list(range(WORLD)):
            raise ValueError("The actual training sampler did not register all sixteen ranks")
        initializer = [self.initial if state.is_world_process_zero else None]
        dist.broadcast_object_list(initializer, src=0)
        if initializer[0] != INITIAL:
            raise ValueError("The fresh adapter initializer differs from the qualified run")
        if state.is_world_process_zero:
            atomic_json(Path(os.environ["TRAINING_FLOW_DIR"]) / "formal-dose-sampler.json",
                        {"candidate_rows": ROWS, "native_eligible_rows": ROWS // WORLD * WORLD,
                         "native_tail_excluded": ROWS % WORLD, "world_size": WORLD, "horizon": UPDATES,
                         "batch": WORLD * ACCUMULATION, "initial_adapter_sha256": INITIAL, "ranks": plans})
        return control

    def on_step_end(self, args, state, control, **kwargs):
        import torch.distributed as dist

        expected = state.global_step * ACCUMULATION
        samples = [None] * WORLD
        planned_slice = self.indices[expected - ACCUMULATION:expected]
        dist.all_gather_object(samples, {"total": self.microbatches, "sha256": index_digest(planned_slice)})
        if any(rank["total"] != expected for rank in samples):
            raise ValueError(f"Global step {state.global_step} has an incomplete batch on at least one rank")
        if state.is_world_process_zero:
            append_receipt(Path(os.environ["TRAINING_FLOW_DIR"]) / "exposures.jsonl",
                           {"global_step": state.global_step, "actual_samples": WORLD * ACCUMULATION,
                            "cumulative_presentations": WORLD * expected, "ranks": samples})
        return super().on_step_end(args, state, control, **kwargs)

    def on_train_end(self, args, state, control, **kwargs):
        control = super().on_train_end(args, state, control, **kwargs)
        expected_updates = self.validation_updates or UPDATES
        if state.global_step != expected_updates or self.microbatches != expected_updates * ACCUMULATION:
            raise RuntimeError("Training stopped before the exact sample budget")
        return control


callbacks_map["gemma_gsm8k_full_dose"] = GemmaGsm8kFullDoseProgress
