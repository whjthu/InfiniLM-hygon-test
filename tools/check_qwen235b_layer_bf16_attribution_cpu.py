from hashlib import sha256

import torch

from qwen235b_layer_bf16_equality_diagnostics import compare, digest, shadow_distance


def main():
    torch.set_num_threads(1)
    nominal = torch.tensor([1.0, -1.0, 0.0], dtype=torch.bfloat16)
    signed_zero = torch.tensor([1.0, -1.0, -0.0], dtype=nominal.dtype)
    assert compare(nominal, signed_zero)["exact_values"]
    assert digest(nominal) != digest(signed_zero)
    raw = nominal.view(torch.uint8).numpy().tobytes()
    assert digest(nominal) == sha256(raw).hexdigest()
    one_ulp = torch.tensor([1.0078125, -1.0078125, 0.0], dtype=nominal.dtype)
    delta = compare(one_ulp, nominal)
    assert delta["mismatched_values"] == 2 and delta["max_bf16_ulp_distance"] == 1
    assert delta["max_abs"] == 0.0078125
    assert compare(torch.tensor([True, False]), torch.tensor([True, True]))["mismatched_values"] == 1
    assert not compare(nominal[:1], nominal)["same_type_and_extent"]
    assert not compare(nominal.float(), nominal)["same_type_and_extent"]

    rows = torch.tensor([[[1.0, 0.33203125]], [[0.9921875, -0.8046875]]], dtype=nominal.dtype)
    weight = torch.tensor([[0.3984375, 0.30078125], [-0.1015625, 1.140625]], dtype=nominal.dtype)
    expected = torch.nn.functional.linear(rows.float(), weight.float())
    report = shadow_distance(rows, expected.bfloat16(), weight)
    assert report["native_vs_fp32_max_abs"] > 0
    assert report["native_vs_fp32_rounded_bf16"]["exact_values"]
    print({"cpu_checks": 9, "torch": torch.__version__, "actual_gpu_tensors": 0, "model_payload_bytes": 0})


if __name__ == "__main__":
    main()
