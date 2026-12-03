"""Qualify BF16 expansion using two bounded rows from the published Pro checkpoint."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from check_primus_dtk_provider import read_pinned
from decode_deepseek_v4_pro_storage_rows import decode_attention_row, decode_routed_expert_row
from deepseek_v4_pro_quantized_weights import unpack_fp4_expert, unpack_fp8_block


ROW_FILES = {
    "expert_fp4.bin": 3584,
    "expert_e8m0.bin": 224,
    "attention_fp8.bin": 7168,
    "attention_e8m0.bin": 56,
}
SHARD_SHA256 = "a2eba858e27f76c45c72be841904fdab61430038d10a6eb1315382c463edd05b"
HEADER_SHA256 = "b90fedfcdc1b220e05eaa4e48427d99638c9da8f31195217056af72917205ca9"
REVISION = "b5968e9190ef611bbf34a7229255be88a0e937c1"


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    args = parser.parse_args()
    receipt = json.loads(read_pinned(args.directory / "receipt.json", args.receipt_sha256))
    if (receipt["revision"], receipt["publisher_shard_sha256"], receipt["header_sha256"], receipt["row"]) != (
        REVISION, SHARD_SHA256, HEADER_SHA256, 0
    ) or set(receipt["rows"]) != set(ROW_FILES):
        raise ValueError("Expected publisher-proven shard 02 and the exact two row-0 weight/scale pairs")
    blobs = {name: read_pinned(args.directory / name, receipt["rows"][name]["sha256"]) for name in ROW_FILES}
    if any(len(blob) != ROW_FILES[n] for n, blob in blobs.items()):
        raise ValueError("A selected publisher weight row has an unexpected physical extent")

    import torch
    expert = torch.tensor(list(blobs["expert_fp4.bin"]), dtype=torch.uint8).unsqueeze(0)
    expert_scales = torch.tensor(list(blobs["expert_e8m0.bin"]), dtype=torch.uint8).unsqueeze(0)
    attention = torch.tensor(list(blobs["attention_fp8.bin"]), dtype=torch.uint8).reshape(56, 128)
    attention_scales = torch.tensor(list(blobs["attention_e8m0.bin"]), dtype=torch.uint8)
    expected_expert = decode_routed_expert_row(blobs["expert_fp4.bin"], blobs["expert_e8m0.bin"])
    expected_attention = decode_attention_row(blobs["attention_fp8.bin"], blobs["attention_e8m0.bin"])
    decoded = [
        ("expert", unpack_fp4_expert(expert, expert_scales).flatten(), expected_expert),
        ("attention", torch.cat([unpack_fp8_block(row[None], scale[None]).flatten()
                                 for row, scale in zip(attention, attention_scales, strict=True)]), expected_attention),
    ]
    output = {}
    for name, actual, reference in decoded:
        expected = torch.tensor(reference, dtype=torch.float32).bfloat16()
        if not torch.equal(actual, expected) or not torch.isfinite(actual).all() or not actual.count_nonzero():
            raise ValueError(f"Native BF16 expansion differs from the independent original-format {name} reference")
        output[name] = {"logical_values": actual.numel(), "nonzero_values": actual.count_nonzero().item(),
                        "bf16_sha256": sha256(actual.view(torch.uint8).numpy().tobytes()).hexdigest()}
    print(json.dumps({"published_shard_sha256": SHARD_SHA256, "receipted_input_bytes": sum(ROW_FILES.values()),
                      "rows": output, "whole_checkpoint_loaded": False, "optimizer_updates": 0}, sort_keys=True))


if __name__ == "__main__":
    main()
