"""Check a pinned Primus source tree and provider imports in a zero-GRES DTK step."""

from argparse import ArgumentParser
import ast
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys


SOURCES = {
    "checkpoint_loader": "primus/backends/megatron/checkpoint/native_loader_qwen3.py",
    "qwen_model": "primus/configs/models/megatron/qwen3_235B_A22B.yaml",
    "qwen_sft": "examples/megatron/configs/MI355X/qwen3_235B_A22B-BF16-sft.yaml",
    "glm_recipe": "examples/megatron/configs/MI355X/glm5_3_flash-BF16-pretrain.yaml",
    "deepseek_model": "primus/configs/models/megatron/deepseek_v4_pro.yaml",
    "deepseek_launcher": "examples/megatron/models/deepseek-v4/run_deepseek_v4_pro_muon.sh",
}
MODULES = (
    "torch",
    "megatron.core",
    "transformer_engine.pytorch",
    "primus",
    "primus.backends.megatron.checkpoint.native_loader_qwen3",
)
DISTRIBUTIONS = ("torch", "megatron-core", "transformer-engine", "safetensors")
IMPORT_CHECK = """
import importlib, json, sys
name = sys.argv[1]
try:
    module = importlib.import_module(name)
    evidence = {"imported": True, "version": str(getattr(module, "__version__", ""))}
    if name == "torch":
        left = module.ones((4, 4), dtype=module.bfloat16, device="cpu", requires_grad=True)
        (left @ left).float().sum().backward()
        evidence.update(hip=module.version.hip, grad_dtype=str(left.grad.dtype),
                        cpu_bf16_matmul_backward=bool((left.grad == 8).all()))
    if name.endswith("native_loader_qwen3"):
        evidence["provider_functions"] = {
            k: callable(getattr(module, k, None))
            for k in ("derive_megatron_fields", "build_mcore_state_dict", "convert")}
except Exception as exc:
    evidence = {"imported": False, "error_type": type(exc).__name__,
                "missing": getattr(exc, "name", None), "detail": str(exc)[-300:]}
print("PROVIDER_CHECK=" + json.dumps(evidence))
"""


def read_pinned(path: Path, expected_hash: str) -> bytes:
    if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
        raise ValueError(f"Invalid SHA-256 pin for {path.name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"SHA-256 differs for {path.name}")
    return data


def summarize_sources(source: Path, receipt_hash: str) -> dict:
    receipt = json.loads(read_pinned(source / "source-receipt.json", receipt_hash))
    summaries = {}
    for name, relative in SOURCES.items():
        path = source / relative
        expected = receipt["manifest"][relative]
        data = read_pinned(path, expected)
        summary = {"sha256": expected}
        if path.suffix == ".py":
            module = ast.parse(data, filename=relative)
            summary["functions"] = [
                node.name for node in module.body if isinstance(node, ast.FunctionDef)
            ]
        summaries[name] = summary
    return {"revision": receipt["commit"], "files": summaries}


def import_probe(name: str, env: dict) -> dict:
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-c", IMPORT_CHECK, name],
            env=env, capture_output=True, text=True, timeout=30,
        )
    except subprocess.TimeoutExpired:
        return {"imported": False, "timed_out": True}
    for line in reversed(result.stdout.splitlines()):
        if line.startswith("PROVIDER_CHECK="):
            return {"exit": result.returncode, **json.loads(line.split("=", 1)[1])}
    return {"imported": False, "exit": result.returncode, "stderr_tail": result.stderr[-300:]}


def installed_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--source-receipt-sha256", required=True)
    parser.add_argument("--qwen-config", required=True, type=Path)
    parser.add_argument("--qwen-config-sha256", required=True)
    args = parser.parse_args()
    visibility = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    job, step = (os.environ.get(k, "") for k in ("SLURM_JOB_ID", "SLURM_STEP_ID"))
    if any(os.environ.get(k) != "" for k in visibility) or not (job.isdigit() and step.isdigit()):
        parser.error("requires a Slurm step with empty CUDA/HIP/ROCR visibility")
    source = args.source.resolve()
    report = summarize_sources(source, args.source_receipt_sha256)
    config = json.loads(read_pinned(args.qwen_config, args.qwen_config_sha256))
    report["qwen_config"] = {key: config[key] for key in (
        "model_type", "num_hidden_layers", "hidden_size", "num_experts",
        "num_experts_per_tok", "torch_dtype",
    )}
    env = {
        **os.environ, "PYTHONNOUSERSITE": "1", "OMP_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "PYTHONPATH": os.pathsep.join(filter(None, (str(source), os.environ.get("PYTHONPATH")))),
    }
    report.update(
        slurm_step=f"{job}.{step}", python=sys.version.split()[0],
        distributions={name: installed_version(name) for name in DISTRIBUTIONS},
        imports={name: import_probe(name, env) for name in MODULES},
        checkpoint_payload_bytes_read=0, optimizer_updates=0,
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
