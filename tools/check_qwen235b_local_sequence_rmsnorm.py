"""Check token-sharded local RMSNorm through Megatron's real TP gradient finalizer."""

from argparse import ArgumentParser
from datetime import timedelta
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace
import typing


FINALIZER_SHA = "4b9cfce7c55487a606d3c5192b8da8044a6383bcc670e0ded18846b6d3221c1b"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path, required=True)
    parser.add_argument("--norm-sha256", required=True)
    parser.add_argument("--rendezvous", type=Path, required=True)
    args = parser.parse_args()
    if not hasattr(typing, "override"):
        from typing_extensions import override
        typing.override = override
    import torch
    import torch.distributed as dist
    from megatron.core.distributed.finalize_model_grads import _allreduce_non_tensor_model_parallel_grads
    from megatron.core.models.backends import LocalSpecProvider
    from megatron.core.transformer.torch_norm import WrappedTorchNorm

    if torch.cuda.is_available() or os.environ.get("SLURM_NTASKS") != "2":
        raise ValueError("Expected the declared two Slurm CPU workers with no visible DCU")
    rank = int(os.environ["SLURM_PROCID"])
    for obj, sha in ((WrappedTorchNorm, args.norm_sha256), (_allreduce_non_tensor_model_parallel_grads, FINALIZER_SHA)):
        path = Path(inspect.getfile(obj)).resolve(strict=True)
        if not path.is_relative_to(args.provider) or sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("A different native Megatron provider entered the CPU test")
    dist.init_process_group("gloo", init_method=f"file://{args.rendezvous}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=40))
    try:
        config = SimpleNamespace(sequence_parallel=True, transformer_impl="local", normalization="RMSNorm",
                                 persist_layer_norm=False, layernorm_zero_centered_gamma=False,
                                 memory_efficient_layer_norm=False, params_dtype=torch.bfloat16, qk_layernorm=True)
        checked = []
        for width, qk in ((4096, False), (128, True)):
            builder = LocalSpecProvider().layer_norm(rms_norm=True, for_qk=qk)
            distributed = builder(config, width, eps=1e-6)
            if type(distributed) is not torch.nn.RMSNorm or tuple(distributed.weight.shape) != (width,):
                raise ValueError("The true local spec selected a different normalization implementation or ABI")
            if distributed.weight.dtype != torch.bfloat16 or distributed.weight.sequence_parallel is not True:
                raise ValueError("Native RMSNorm did not create the typed, TP-reduced replicated parameter")
            distributed.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
            reference = torch.nn.RMSNorm(width, eps=1e-6, dtype=torch.bfloat16)
            g = torch.Generator().manual_seed(2352507 + width)
            x = torch.randn((8, width), generator=g).bfloat16()
            dy = torch.rand(x.shape, generator=g).bfloat16() / x.numel()
            span = slice(rank * 4, (rank + 1) * 4)
            full = x.clone().requires_grad_(True)
            local = x[span].clone().requires_grad_(True)
            weights = torch.linspace(0.75, 1.25, width).bfloat16()
            with torch.no_grad():
                distributed.weight.copy_(weights)
                reference.weight.copy_(weights)
            ref_out, local_out = reference(full), distributed(local)
            torch.testing.assert_close(local_out, ref_out[span], atol=0, rtol=0)
            ref_out.backward(dy)
            local_out.backward(dy[span])
            torch.testing.assert_close(local.grad, full.grad[span], atol=0, rtol=0)
            before = distributed.weight.grad.detach().clone()
            partials = [torch.empty_like(before), torch.empty_like(before)]
            dist.all_gather(partials, before)
            _allreduce_non_tensor_model_parallel_grads([distributed], config, tp_group=dist.group.WORLD)
            synced = distributed.weight.grad.detach()
            if torch.equal(before, synced):
                raise ValueError("The existing native finalizer did not reduce the sequence-sharded gradient")
            torch.testing.assert_close(synced, partials[0] + partials[1], atol=0, rtol=0)
            max_delta = (synced.float() - reference.weight.grad.float()).abs().max().item()
            rounding_limit = torch.finfo(torch.bfloat16).eps * sum(p.float().abs().max().item() for p in partials)
            if not 0 <= max_delta <= rounding_limit:
                raise ValueError("TP gradient deviated from the unsharded reference beyond BF16 partial-sum rounding")
            checked.append({"hidden_size": width, "matches_unsharded_forward_exactly": True,
                            "matches_unsharded_input_grad_exactly": True,
                            "matches_native_tp_sum_exactly": True, "max_weight_grad_delta": max_delta,
                            "bf16_rounding_limit": rounding_limit})
        for name, test in (
            ("unsupported_persist", dict(persist_layer_norm=True)),
            ("unsupported_layernorm_sp", dict(normalization="LayerNorm")),
        ):
            try:
                WrappedTorchNorm(SimpleNamespace(**(vars(config) | test)), 128)
            except AssertionError:
                continue
            raise ValueError(f"The narrow fix unexpectedly enabled {name}")
        print(json.dumps({"rank": rank, "slurm_step": os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"],
                          "backend": dist.get_backend(), "qualified": checked, "whole_model_updates": 0}, sort_keys=True),
              flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
