"""Check original Megatron TP primitives and local attention LoRA on two native ranks."""

from argparse import ArgumentParser
import json
import os

import torch
from torch.distributed import all_gather, destroy_process_group, get_rank, get_world_size, init_process_group
from torch.nn import functional as F

from megatron.core import parallel_state
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from primus_qwen235b_local_tp_lora import LocalAttentionLoRA


def check_linear(kind: str, config, group, device: torch.device) -> dict:
    rank = get_rank()
    raw = torch.arange(64, dtype=config.params_dtype, device=device).reshape(8, 8) / 64
    sample = torch.arange(32, dtype=config.params_dtype, device=device).reshape(4, 8) / 32
    seq = slice(2 * rank, 2 * (rank + 1))
    if kind == "column":
        linear = ColumnParallelLinear(8, 8, config=config, init_method=torch.nn.init.zeros_,
                                      bias=False, gather_output=False, tp_group=group)
        expected_weight = raw[4 * rank:4 * (rank + 1), :]
        data = sample[seq] if config.sequence_parallel else sample
    else:
        linear = RowParallelLinear(8, 8, config=config, init_method=torch.nn.init.zeros_,
                                   bias=False, input_is_parallel=True, skip_bias_add=False, tp_group=group)
        expected_weight = raw[:, 4 * rank:4 * (rank + 1)]
        data = sample[:, 4 * rank:4 * (rank + 1)].contiguous()
    with torch.no_grad():
        linear.weight.copy_(expected_weight)
    baseline, _ = linear(data)
    module = LocalAttentionLoRA(linear, rank=2, alpha=4, seed=235)
    initial, _ = module(data)
    assert torch.equal(initial, baseline) and not module.lora_b.count_nonzero()
    optimizer = torch.optim.AdamW([module.lora_a, module.lora_b], lr=1e-2, weight_decay=0)
    initial.square().mean().backward()
    assert module.weight.grad is None and module.lora_b.grad.count_nonzero() and not module.lora_a.grad.count_nonzero()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    trained, _ = module(data)
    trained.square().mean().backward()
    assert module.lora_a.grad.count_nonzero() and module.lora_b.grad.count_nonzero()
    assert torch.equal(module.weight, expected_weight)
    a = [torch.empty_like(module.lora_a) for _ in range(2)]
    b = [torch.empty_like(module.lora_b) for _ in range(2)]
    all_gather(a, module.lora_a)
    all_gather(b, module.lora_b)
    if kind == "column":
        assert torch.equal(a[0], a[1])
        part_grad = [torch.empty_like(module.lora_a.grad) for _ in range(2)]
        all_gather(part_grad, module.lora_a.grad)
        assert torch.equal(part_grad[0], part_grad[1])
        dense = F.linear(sample, raw) + 2 * F.linear(F.linear(sample, a[0]), torch.cat(b))
        expected = dense[:, 4 * rank:4 * (rank + 1)]
    else:
        assert torch.equal(b[0], b[1])
        expected = F.linear(sample, raw) + 2 * F.linear(F.linear(sample, torch.cat(a, dim=1)), b[0])
        if config.sequence_parallel:
            expected = expected[seq]
    rtol, atol = (0.025, 0.01) if config.params_dtype == torch.bfloat16 else (1e-6, 1e-7)
    assert torch.allclose(trained, expected, rtol=rtol, atol=atol)
    names = set(module.sharded_state_dict())
    assert {"base.weight", "lora_a", "lora_b"} <= names
    return {"zero_delta_at_init": True, "nonzero_a_gradient_after_first_update": True,
            "frozen_weight_unchanged": True, "dense_output_equivalence": True,
            "sharded_checkpoint_keys": sorted(names)}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sequence-only", action="store_true")
    args = parser.parse_args()
    job, step = (os.environ.get(k, "") for k in ("SLURM_JOB_ID", "SLURM_STEP_ID"))
    if not (job.isdigit() and step.isdigit()):
        raise ValueError("Native component test requires a numbered Slurm step")
    if args.device == "cuda":
        if not torch.version.hip or torch.version.cuda or torch.cuda.device_count() != 2:
            raise ValueError("Device test requires exactly two real visible HIP devices")
        rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        floor = 16 << 30
        startup_free, total = torch.cuda.mem_get_info(device)
        if startup_free < floor:
            raise ValueError("Device free memory is below the 16 GiB component floor")
        torch.cuda.reset_peak_memory_stats(device)
        backend, precision = "nccl", torch.bfloat16
    else:
        if any(os.environ.get(k) != "" for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")):
            raise ValueError("CPU TP diagnostic requires empty CUDA, HIP and ROCr visibility")
        device, backend, precision = torch.device("cpu"), "gloo", torch.float32
    init_process_group(backend=backend)
    try:
        assert get_world_size() == 2
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=2)
        if args.device == "cuda":
            model_parallel_cuda_manual_seed(235)
        group = parallel_state.get_tensor_model_parallel_group()
        checked = {}
        for sequence in ((True,) if args.sequence_only else (False, True)):
            config = ModelParallelConfig(tensor_model_parallel_size=2, params_dtype=precision,
                                         use_cpu_initialization=args.device == "cpu", gradient_accumulation_fusion=False,
                                         sequence_parallel=sequence)
            for kind in ("column", "row"):
                checked[kind + ("_with_sp" if sequence else "")] = check_linear(kind, config, group, device)
        memory = None
        if args.device == "cuda":
            torch.cuda.synchronize(device)
            free, _ = torch.cuda.mem_get_info(device)
            if free < floor:
                raise ValueError("Device free memory falls below the 16 GiB component floor")
            samples = torch.tensor([startup_free, free, total, torch.cuda.max_memory_allocated(device),
                                    torch.cuda.max_memory_reserved(device)], dtype=torch.int64, device=device)
            per_rank = [torch.empty_like(samples) for _ in range(2)]
            all_gather(per_rank, samples)
            memory = [item.tolist() for item in per_rank]
        if get_rank() == 0:
            print(json.dumps({
                "slurm_step": f"{job}.{step}", "ranks": 2, "backend": backend, "dtype": str(precision),
                "device_memory_per_rank": memory,
                "device_memory_fields": ["startup_free", "end_free", "total", "peak_allocated", "peak_reserved"],
                "qualification": "local Megatron TP linear component",
                "original_model_weights_read": 0, "original_model_optimizer_updates": 0,
                "components": checked,
            }, sort_keys=True))
    finally:
        parallel_state.destroy_model_parallel()
        destroy_process_group()


if __name__ == "__main__":
    main()
