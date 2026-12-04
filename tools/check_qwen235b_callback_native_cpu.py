"""Check actual installed model-provider precedence inside the DTK zero-GRES container."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import typing

from check_primus_dtk_provider import read_pinned
from qwen235b_callback_pretrain_config import check_installed_callback


def probe(plan, pin):
    import torch

    if (torch.version.hip != "6.3.26113" or torch.version.cuda or torch.cuda.device_count()
            or any(os.environ.get(k) != "" for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"))):
        raise ValueError("Require the same native DTK runtime with no visible accelerators")
    if not hasattr(typing, "override"):
        from typing_extensions import override
        typing.override = override
    from megatron.training.arguments import parse_args

    buf = io.StringIO()
    initial = sys.argv[:]
    try:
        sys.argv = [initial[0], *plan["megatron_argv_candidate"]]
        with redirect_stdout(buf):
            args = parse_args()
    finally:
        sys.argv = initial
    if (args.num_layers, args.pipeline_model_parallel_size, args.tensor_model_parallel_size,
            args.expert_model_parallel_size, args.global_batch_size, args.seq_length, args.train_iters) != (94,16,4,4,4,512,1):
        raise ValueError("The installed parser did not retain the original full-model dose")
    answer = check_installed_callback(args, plan)
    return {"plan_sha256": pin, "rank": int(os.environ["SLURM_PROCID"]),
            "slurm_step": os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"],
            "actual_visible_accelerators": torch.cuda.device_count(), "hip": torch.version.hip,
            "native_callback_gate": answer}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    a = cli.parse_args()
    print(json.dumps(probe(json.loads(read_pinned(a.plan, a.plan_sha256)), a.plan_sha256), sort_keys=True))
