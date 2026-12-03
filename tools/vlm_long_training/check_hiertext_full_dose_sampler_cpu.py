"""Check the continuous sampler against the real installed Swift sampler on CPU."""

from hashlib import sha256
import inspect
import json
from pathlib import Path

import torch
from swift.dataloader import BatchSamplerShard

from hiertext_full_dose_progress import MICROBATCHES, ROWS, SWIFT_SAMPLER, WORLD, exact_native_indices, index_digest


def check():
    if torch.cuda.is_available():
        raise ValueError("Only the CPU sampler is within this check")
    if sha256(Path(inspect.getfile(BatchSamplerShard)).read_bytes()).hexdigest() != SWIFT_SAMPLER:
        raise ValueError("The installed native sampler differs")

    class NativeCoordinate(BatchSamplerShard):
        @property
        def world_size(self):
            return WORLD

        @property
        def rank(self):
            return self.fixed_rank

    results = []
    source_epoch_counts = []
    for rank in range(WORLD):
        sampler = NativeCoordinate(ROWS, batch_size=1, shuffle=True, drop_last=False, data_seed=42)
        sampler.fixed_rank = rank
        indices, counts = exact_native_indices(sampler)
        if counts != [5298, 4942] or len(indices) != 10240:
            raise ValueError("The split did not carry its native tail into exactly 640 complete updates")
        results.append(indices)
        source_epoch_counts.append(counts)
    realised = [index for logical_slot in zip(*results, strict=True) for index in logical_slot]
    eligible = ROWS // WORLD * WORLD
    g0, g1 = torch.Generator().manual_seed(42), torch.Generator().manual_seed(43)
    expected = torch.randperm(eligible, generator=g0).tolist()
    expected.extend(torch.randperm(eligible, generator=g1).tolist()[:len(realised) - eligible])
    if realised != expected or len(realised) != 81920 or len(set(realised[:eligible])) != eligible:
        raise ValueError("A native order, group boundary or expected total changed")
    update_start = eligible // 128 * 128
    if eligible - update_start != 16 or update_start + 128 - eligible != 112:
        raise ValueError("The native epoch change no longer lands inside the expected full update")
    print(json.dumps({"sampler_sha256": SWIFT_SAMPLER, "device": "cpu", "tested_rank_coordinates": WORLD,
                      "actual_distributed_workers": 0, "presentations_per_rank": MICROBATCHES, "sample_total": len(realised),
                      "native_candidate_rows": ROWS, "native_eligible_rows": eligible,
                      "native_tail_excluded": ROWS - eligible, "epoch_counts_per_rank": source_epoch_counts,
                      "boundary_update": 332, "boundary_update_epoch_slices": [16, 112],
                      "global_order_sha256": index_digest(realised), "rank_order_sha256": [index_digest(x) for x in results]},
                     sort_keys=True))


if __name__ == "__main__":
    check()
