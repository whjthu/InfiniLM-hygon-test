"""Bounded CPU dequantization of original DeepSeek-V4-Pro checkpoint tiles."""

from collections.abc import Iterator


# E2M1 encodes magnitude in the low three bits and sign in bit 3.
E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _raw_bytes(tensor, allowed):
    import torch
    if tensor.device.type != "cpu" or str(tensor.dtype) not in allowed or tensor.element_size() != 1:
        raise ValueError("Expected original one-byte CPU checkpoint data")
    return tensor.view(torch.uint8)


def _e8m0(scale):
    import torch
    bits = _raw_bytes(scale, {"torch.float8_e8m0fnu", "torch.uint8"})
    if (bits == 255).any():
        raise ValueError("E8M0 checkpoint scales contain the reserved NaN code")
    return torch.ldexp(torch.ones_like(bits, dtype=torch.float32), bits.to(torch.int32) - 127)


def unpack_fp4_expert(packed, scale):
    """Decode signed input-channel nibbles with one E8M0 scale per 32 logical values."""
    import torch
    data = _raw_bytes(packed, {"torch.int8", "torch.uint8", "torch.float4_e2m1fn_x2"})
    if data.ndim != 2 or scale.ndim != 2 or data.shape[1] % 16 or tuple(scale.shape) != (
        data.shape[0], data.shape[1] // 16
    ):
        raise ValueError("FP4 experts require packed columns and one scale per row / 32 input channels")
    idx = torch.stack((data & 15, data >> 4), dim=-1).flatten(1)
    magnitude = torch.tensor(E2M1_MAGNITUDES, dtype=torch.float32)[(idx & 7).long()]
    expanded = torch.where(((idx & 8) != 0) & ((idx & 7) != 0), -magnitude, magnitude)
    return _to_bf16((expanded.reshape(data.shape[0], -1, 32) * _e8m0(scale)[..., None]).flatten(1))


def unpack_fp8_block(weight, scale):
    """Decode one cropped E4M3FN tile under its single E8M0 scale."""
    import torch
    data = _raw_bytes(weight, {"torch.float8_e4m3fn", "torch.uint8"})
    if data.ndim != 2 or not all(0 < bound <= 128 for bound in data.shape) or scale.numel() != 1:
        raise ValueError("E4M3FN checkpoint subtiles have one scale and at most 128 values per axis")
    magnitude = data & 127
    if (magnitude == 127).any():
        raise ValueError("An E4M3FN checkpoint tile contains a NaN")
    exponent = ((magnitude >> 3) & 15).to(torch.int32)
    fraction = (magnitude & 7).float() / 8
    mantissa = (exponent != 0).to(torch.float32) + fraction
    power = exponent.clamp(min=1) - 7
    values = torch.ldexp(mantissa, power)
    values = torch.where((data & 128) != 0, -values, values)
    return _to_bf16(values * _e8m0(scale).reshape(()))


def _to_bf16(values):
    import torch
    output = values.to(dtype=torch.bfloat16)
    if not torch.isfinite(output).all():
        raise ValueError("Original quantized tile overflows BF16")
    return output


def quantized_tiles(weight, scales, *, encoding: str, row_range: tuple[int, int],
                    col_range: tuple[int, int]) -> Iterator[tuple[slice, slice, object]]:
    """Read only aligned slices from seekable safetensors and yield destination-local BF16 tiles."""
    rows, columns = weight.get_shape()
    low_row, high_row = row_range
    low_col, high_col = col_range
    if encoding == "E2M1_EXPERT":
        logical = columns * 2
        if logical % 32 or tuple(scales.get_shape()) != (rows, logical // 32):
            raise ValueError("Expert scale dimensions differ from the packed original tensor")
        row_block, col_block, divisor = 128, 32, 2
    elif encoding == "E4M3FN_BLOCK":
        logical = columns
        if tuple(scales.get_shape()) != ((rows + 127) // 128, (columns + 127) // 128):
            raise ValueError("FP8 scale dimensions differ from the original tensor")
        row_block, col_block, divisor = 128, 128, 1
    else:
        raise ValueError("Unsupported original DeepSeek V4 quantization encoding")
    if not 0 <= low_row < high_row <= rows or not 0 <= low_col < high_col <= logical:
        raise ValueError("Partition slice is outside the checkpoint tensor")
    if low_col % col_block or (high_col != logical and high_col % col_block):
        raise ValueError("Column partitions must respect the original scale blocks")
    if encoding == "E4M3FN_BLOCK" and (low_row % row_block or (high_row != rows and high_row % row_block)):
        raise ValueError("FP8 row partitions must respect the original scale blocks")
    for row in range(low_row, high_row, row_block):
        end_row = min(high_row, row + row_block)
        row_slice = slice(row - low_row, end_row - low_row)
        for col in range(low_col, high_col, col_block):
            end_col = min(high_col, col + col_block)
            destination = slice(col - low_col, end_col - low_col)
            raw = weight[row:end_row, col // divisor:end_col // divisor]
            if encoding == "E2M1_EXPERT":
                value = unpack_fp4_expert(raw, scales[row:end_row, col // 32:col // 32 + 1])
            else:
                r, c = row // 128, col // 128
                value = unpack_fp8_block(raw, scales[r:r + 1, c:c + 1])
            yield row_slice, destination, value
