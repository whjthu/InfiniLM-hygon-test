"""Exercise actual no-GRES DTK parser, provider, pair TCP, NFS and dataset before a technical run."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
from hashlib import sha256
from importlib import import_module
import io
import json
import os
from pathlib import Path
import socket
import sys
import typing

from check_primus_dtk_provider import read_pinned
from qwen235b_technical_two_node_probe import exchange
from qwen235b_v4_technical_contract import DATA_HELPER, HELPER_SHA, NORM, NORM_SHA, expected_ranks, frozen_rows, json_sha


def node_preflight(plan, plan_sha, provider, parent, nodes, port):
    rank = int(os.environ["SLURM_PROCID"])
    node = socket.gethostname().split(".", 1)[0]
    if (rank not in (0, 1) or nodes[rank] != node or os.environ["SLURM_JOB_ID"] != parent
            or os.environ["SLURM_LOCALID"] != "0" or os.environ["SLURM_NTASKS"] != "2"):
        raise ValueError("The preflight does not match two exact nodes under the approved parent")
    if any(os.environ.get(k) != "" for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")):
        raise ValueError("All accelerator visibility must be disabled for this step")

    import torch

    if torch.version.hip != "6.3.26113" or torch.__version__.split("+")[0] != "2.10.0" or torch.cuda.device_count():
        raise ValueError("The exact previously qualified DTK with zero GRES is required")
    if not hasattr(typing, "override"):
        from typing_extensions import override
        typing.override = override
    from megatron.core.datasets import utils as dataset_native
    from megatron.core.transformer.torch_norm import WrappedTorchNorm
    from megatron.training.arguments import parse_args

    report = io.StringIO()
    helper = provider / DATA_HELPER
    read_pinned(helper, HELPER_SHA)
    read_pinned(provider / NORM, NORM_SHA)
    before = helper.stat().st_mtime_ns
    with redirect_stdout(report):
        dataset_native.compile_helpers()
        cxx = import_module("megatron.core.datasets.helpers_cpp")
        original = sys.argv[:]
        try:
            sys.argv = [original[0], *plan["megatron_argv_candidate"]]
            args = parse_args()
        finally:
            sys.argv = original
    if Path(cxx.__file__).resolve(strict=True) != helper or helper.stat().st_mtime_ns != before:
        raise ValueError("The exact .4471 binary was not imported unchanged from the mounted provider")
    norm_module = import_module(WrappedTorchNorm.__module__)
    if Path(norm_module.__file__).resolve(strict=True) != provider / NORM:
        raise ValueError("The live runtime did not import the .4481 patched norm")
    from gpt_builders import gpt_builder
    from model_provider import model_provider
    from primus.backends.megatron.sft.forward_step import create_sft_forward_step
    if not all(callable(item) for item in (gpt_builder, model_provider, create_sft_forward_step)):
        raise ValueError("The original entire GPT provider and SFT forward are not importable")

    native = {k: getattr(args, k) for k in ("tensor_model_parallel_size", "pipeline_model_parallel_size",
              "expert_model_parallel_size", "expert_tensor_parallel_size", "context_parallel_size", "sequence_parallel",
              "no_persist_layer_norm", "num_layers", "num_experts", "global_batch_size", "seq_length", "bf16",
              "num_workers", "train_iters", "transformer_impl", "pipeline_model_parallel_layout")}
    required = (4, 4, 4, 1, 1, True, True, 94, 128, 4, 512, True, 0, 1, "local", "Et*23|t*24|t*24|t*23L")
    if tuple(native.values()) != required:
        raise ValueError(f"The actual native CLI parser did not produce the exact configuration: {native}")
    checkpoint = Path(plan["checkpoint"])
    config = json.loads(read_pinned(checkpoint / "config.json", plan["config_sha256"]))
    index = json.loads(read_pinned(checkpoint / "model.safetensors.index.json", plan["index_sha256"]))
    if config["num_hidden_layers"] != 94 or config.get("quantization_config") or config.get("torch_dtype") not in ("bfloat16", None):
        raise ValueError("Unexpected original model type")
    filenames = sorted(set(index["weight_map"].values()))
    files = []
    for filename in filenames:
        source = (checkpoint / filename).resolve(strict=True)
        if source.parent != checkpoint or source.name != filename:
            raise ValueError("A checkpoint shard escapes the original directory")
        s = source.stat()
        files.append((filename, s.st_ino, s.st_size))
    if len(files) != 118 or sum(r[2] for r in files) != 470191875040:
        raise ValueError("The worker cannot see all 118 actual original checkpoint files")
    data = frozen_rows(plan)
    rank_bytes = expected_ranks(plan, index["weight_map"])
    memory = {line.partition(":")[0]: line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()}
    available = int(memory["MemAvailable"]) // 1024
    if available < 128000:
        raise ValueError("The physical host cannot guarantee the exact original 128000 MiB step scope")
    duration = exchange(nodes, rank, port, plan_sha)
    return {"rank": rank, "node": node, "slurm_step": f"{parent}.{os.environ['SLURM_STEP_ID']}",
        "zero_gres_dtk": True, "dtk_torch": torch.__version__, "dtk_hip": torch.version.hip,
        "native_parse": native, "full_gpu_validate_args": False, "observed_provider_paths": {
            "native_dataset_helper": str(helper), "native_sequence_rmsnorm": str(provider / NORM)},
        "dataset_helper_sha256": HELPER_SHA, "norm_sha256": NORM_SHA, "plan_sha256": plan_sha,
        "argv_sha256": json_sha(plan["megatron_argv_candidate"]), "original_tensor_names": 36945,
        "original_shards": 118, "checkpoint_payload_bytes_read": 0, "whole_model_optimizer_updates": 0,
        "shard_identity_sha256": json_sha(files), "data": data, "rank_copy_plan": rank_bytes,
        "available_host_memory_mib": available, "tcp_roundtrip_seconds": duration,
        "parser_diagnostics_sha256": sha256(report.getvalue().encode()).hexdigest()}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--provider", type=Path, required=True)
    cli.add_argument("--parent", required=True)
    cli.add_argument("--nodes", nargs=2, required=True)
    cli.add_argument("--port", type=int, required=True)
    a = cli.parse_args()
    plan = json.loads(read_pinned(a.plan, a.plan_sha256))
    result = node_preflight(plan, a.plan_sha256, a.provider, a.parent, a.nodes, a.port)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")), flush=True)
