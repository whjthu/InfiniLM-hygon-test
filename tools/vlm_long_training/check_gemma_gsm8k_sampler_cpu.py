"""Check all sixteen GSM8K rank streams against the installed Swift sampler."""

from hashlib import sha256
import inspect
import json
from pathlib import Path

import torch
from swift.dataloader import BatchSamplerShard

from continuous_sft_batches import SAMPLER_SHA256, continuous_indices, index_digest


ROWS, WORLD, ACCUMULATION, UPDATES = 6961, 16, 8, 384


def main():
    if torch.cuda.is_available() or sha256(Path(inspect.getfile(BatchSamplerShard)).read_bytes()).hexdigest() != SAMPLER_SHA256:
        raise ValueError("The proof must use the pinned Swift sampler without accelerators")

    class Coordinate(BatchSamplerShard):
        @property
        def world_size(self):
            return WORLD

        @property
        def rank(self):
            return self.fixed_rank

    rank_streams = []
    epoch_counts = [435] * 7 + [27]
    for rank in range(WORLD):
        sampler = Coordinate(ROWS, batch_size=1, shuffle=True, drop_last=False, data_seed=42)
        sampler.fixed_rank = rank
        indices, counts = continuous_indices(sampler, rows=ROWS, world=WORLD, accumulation=ACCUMULATION, updates=UPDATES)
        if counts != epoch_counts:
            raise ValueError("Native epoch tails do not add up to the exact approved batch dose")
        rank_streams.append(indices)
    combined = [index for batch in zip(*rank_streams, strict=True) for index in batch]
    eligible = ROWS // WORLD * WORLD
    expected = []
    for epoch, count in enumerate(epoch_counts):
        generator = torch.Generator().manual_seed(42 + epoch)
        expected.extend(torch.randperm(eligible, generator=generator).tolist()[:count * WORLD])
    batch = WORLD * ACCUMULATION
    boundaries = [{"update": index // batch + 1,
                   "epoch_tail": index % batch, "next_epoch_head": batch - index % batch}
                  for index in range(eligible, len(combined), eligible) if index % batch]
    if combined != expected or len(combined) != batch * UPDATES or boundaries[0] != {
            "update": 55, "epoch_tail": 48, "next_epoch_head": 80}:
        raise ValueError("The continuous stream changed row order, a batch boundary or total exposure")
    print(json.dumps({"schema": 1, "device": "cpu", "native_sampler_sha256": SAMPLER_SHA256,
                      "rank_coordinates": WORLD, "native_rows": ROWS, "native_eligible_rows": eligible,
                      "native_tail_excluded": ROWS - eligible, "epoch_counts_per_rank": epoch_counts,
                      "total_exposures": len(combined), "global_batch": batch, "updates": UPDATES,
                      "cross_epoch_batches": boundaries, "global_order_sha256": index_digest(combined),
                      "rank_order_sha256": [index_digest(indices) for indices in rank_streams]},
                     sort_keys=True))


if __name__ == "__main__":
    main()
