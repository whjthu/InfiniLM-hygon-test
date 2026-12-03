"""Validate pinned Megatron CLI and the exact original Qwen technical dose without GPUs."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import typing

from check_primus_dtk_provider import read_pinned
from run_qwen235b_local_megatron_sft import verify_runtime_args


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    opts = parser.parse_args()
    parent, step = (os.environ.get(key, "") for key in ("SLURM_JOB_ID", "SLURM_STEP_ID"))
    if not (parent.isdigit() and step.isdigit()):
        raise ValueError("Expected a numbered native validation step")
    observed_cards = 0
    if opts.device == "cpu":
        if any(os.environ.get(k) != "" for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")):
            raise ValueError("The CPU diagnostic requires all DCU visibility disabled")
    else:
        import torch
        if not torch.version.hip or torch.version.cuda or torch.cuda.device_count() != 1:
            raise ValueError("Device capability validation requires exactly one real Hygon DCU")
        torch.cuda.set_device(0)
        observed_cards = torch.cuda.device_count()
    plan = json.loads(read_pinned(opts.plan, opts.plan_sha256))
    rank_count = plan["tp"] * plan["pp"] * plan["dp"]
    if not hasattr(typing, "override"):
        from typing_extensions import override
        typing.override = override
    from megatron.training.arguments import parse_and_validate_args
    from megatron.training.argument_utils import gpt_config_from_args, pretrain_cfg_container_from_args

    sys.argv = [sys.argv[0], *plan["megatron_argv_candidate"]]
    os.environ.update(WORLD_SIZE=str(rank_count), RANK="0", LOCAL_RANK="0")
    recorded = io.StringIO()
    with redirect_stdout(recorded):
        args = parse_and_validate_args(args_defaults={"tokenizer_type": "HuggingFaceTokenizer"})
        verify_runtime_args(args, plan)
        model_cfg = gpt_config_from_args(args)
        runner = pretrain_cfg_container_from_args(args, model_cfg)
    print(json.dumps({
        "slurm_step": f"{parent}.{step}", "native_cli_accepted": True, "configured_rank_count": rank_count,
        "visible_device_count": observed_cards, "actual_distributed_ranks": 0,
        "checkpoint_payload_bytes_read": 0, "optimizer_updates": 0,
        "validated_megatron_argv_sha256": sha256(
            json.dumps(plan["megatron_argv_candidate"], separators=(",", ":")).encode()
        ).hexdigest(),
        "plan_sha256": opts.plan_sha256,
        "native_model_config": type(model_cfg).__name__, "native_run_config": type(runner).__name__,
        "native_cli_stdout_sha256": sha256(recorded.getvalue().encode()).hexdigest(),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
