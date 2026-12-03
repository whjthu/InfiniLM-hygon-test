"""Connect frozen Instruct-2507 token rows to Megatron's non-packed SFT forward."""

import json
from pathlib import Path

from check_primus_dtk_provider import read_pinned


def checked_row(row: dict, *, sequence_length: int, vocab_size: int, pad: int) -> dict:
    tokens, labels = row["input_ids"], row["labels"]
    if not (0 < len(tokens) == len(labels) <= sequence_length and 0 <= pad < vocab_size):
        raise ValueError("Invalid SFT row lengths, requested context or padding token")
    if any(type(v) is not int or not 0 <= v < vocab_size for v in tokens):
        raise ValueError("Original token ID is outside the vocabulary")
    mask = [int(v != -100) for v in labels]
    if not any(mask) or any(type(v) is not int or not 0 <= v < vocab_size for v in labels if v != -100):
        raise ValueError("A supervised label is outside the vocabulary or the row has no target")
    masked = [item if enabled else pad for (item, enabled) in zip(labels, mask)]
    if any(enable and label != next_token for enable, label, next_token in zip(mask, labels, tokens[1:])):
        raise ValueError("Supervised labels are not one-token shifted")
    extra = sequence_length - len(tokens)
    return {"input_ids": tokens + [pad] * extra, "labels": masked + [pad] * extra,
            "loss_mask": mask + [0] * extra}


class FrozenTokenDataset:
    """Megatron forward_step receives separate token IDs, valid labels and loss-mask tensors."""

    def __init__(self, directory: Path, receipt_sha: str, split: str, *,
                 sequence_length: int, vocab_size: int, pad: int):
        if split not in ("train", "dev"):
            raise ValueError("Only the frozen smoke train and development splits are defined")
        receipt = json.loads(read_pinned(directory / "receipt.json", receipt_sha))
        split_info = receipt["splits"][split]
        lines = read_pinned(directory / f"{split}.jsonl", split_info["encoded_sha256"]).splitlines()
        if len(lines) != split_info["rows"]:
            raise ValueError(f"The frozen {split} row count differs")
        self.rows = []
        self.ids = set()
        for line in lines:
            row = json.loads(line)
            key = row["id"]
            if not key or key in self.ids:
                raise ValueError(f"Repeated or missing {split} row ID")
            self.ids.add(key)
            self.rows.append(checked_row(row, sequence_length=sequence_length, vocab_size=vocab_size, pad=pad))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        import torch
        return {
            key: torch.tensor(values, dtype=torch.float32 if key == "loss_mask" else torch.int64)
            for key, values in self.rows[index].items()
        }


def consumed_rank_indices(*, consumed: int, global_batch: int, dp: int, rank: int,
                          micro_batch: int, rows: int) -> tuple[int, ...]:
    """Return this rank's positions in the next update of a non-shuffled technical prefix."""
    if not (
        0 <= consumed <= rows and 0 <= rank < dp and micro_batch > 0
        and global_batch > 0 and global_batch % (dp * micro_batch) == 0
        and consumed % global_batch == 0 and consumed + global_batch <= rows
    ):
        raise ValueError("Invalid data-parallel rank or non-resumable optimizer boundary")
    return tuple(
        index
        for base in range(consumed, consumed + global_batch, dp * micro_batch)
        for index in range(base + rank * micro_batch, base + (rank + 1) * micro_batch)
    )
