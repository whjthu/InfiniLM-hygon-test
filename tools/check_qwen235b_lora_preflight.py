"""Inspect the original Qwen3-235B BF16 headers and a potential LoRA runtime."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib import import_module, metadata
import inspect
import json
from math import prod
import os
from pathlib import Path
import re
from struct import unpack


MODEL = dict(model_type="qwen3_moe", num_hidden_layers=94, hidden_size=4096,
             num_experts=128, num_experts_per_tok=8, moe_intermediate_size=1536,
             num_attention_heads=64, num_key_value_heads=4, head_dim=128, vocab_size=151936)
EDGE = {"model.embed_tokens.weight": "first", "model.norm.weight": "last", "lm_head.weight": "last"}
LAYERS = re.compile(r"model\.layers\.(\d+)\.(.+)")
EXPERT = re.compile(r"mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight")
SHARD = re.compile(r"model-(\d{5})-of-00118\.safetensors")
SITES = ("usr/local/lib/python*/site-packages", "usr/local/lib/python*/dist-packages",
         "usr/lib/python*/site-packages",
         "usr/lib/python*/dist-packages", "opt/venv/lib/python*/site-packages",
         "opt/conda/lib/python*/site-packages", "opt/dtk/lib/python*/site-packages")
PROVIDERS = {"swift": "swift/__init__.py", "swift_megatron": "swift/megatron/__init__.py",
             "megatron_core": "megatron/core/__init__.py", "megatron_bridge": "megatron/bridge/__init__.py",
             "mcore_bridge": "mcore_bridge/__init__.py",
             "transformer_engine": "transformer_engine/__init__.py", "torch": "torch/__init__.py",
             "transformers_qwen3_moe": "transformers/models/qwen3_moe/modeling_qwen3_moe.py"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def unique_pairs(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON members")
    return result


def read_json(raw):
    return json.loads(raw, object_pairs_hook=unique_pairs)


def header(path):
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        prefix = stream.read(8)
        require(len(prefix) == 8, f"Partial safetensors header prefix in {path.name}")
        n = unpack("<Q", prefix)[0]
        require(2 <= n <= min(16 << 20, size - 8), f"Unexpected header size in {path.name}")
        raw = stream.read(n)
        require(len(raw) == n, f"Partial safetensors header in {path.name}")
    records = read_json(raw)
    records.pop("__metadata__", None)
    payload = size - n - 8
    cursor = 0
    for tensor, item in sorted(records.items(), key=lambda pair: pair[1]["data_offsets"][0]):
        start, end = item["data_offsets"]
        shape = item["shape"]
        require(item["dtype"] == "BF16" and all(type(d) is int and d > 0 for d in shape)
                and start == cursor and start < end <= payload and end - start == prod(shape) * 2,
                f"Unexpected dtype, range or shape for {tensor} in {path.name}")
        cursor = end
    require(cursor == payload, f"Weight ranges do not fill {path.name}")
    return records, size, n, digest(raw)


def stages(layer_bytes, edges, *, nodes, tp, pp, dp, ep, etp, global_batch=128):
    require(tp * pp * dp == nodes * 8 and tp * dp % (ep * etp) == 0 and MODEL["num_experts"] % ep == 0
            and global_batch % dp == 0, "Invalid declared LoRA geometry")
    low, extra = divmod(len(layer_bytes), pp)
    # Balance smaller edge stages for the input embeddings and output logits.
    layout = [low + int(0 < i <= extra) for i in range(pp)]
    cursor = 0
    split = []
    for i, count in enumerate(layout):
        left, right = cursor, cursor + count
        dense = sum(layer_bytes[k]["dense"] for k in range(left, right))
        experts = sum(layer_bytes[k]["experts"] for k in range(left, right))
        peripherals = (edges["first"] if i == 0 else 0) + (edges["last"] if i == pp - 1 else 0)
        require(experts % (ep * etp) == 0, "Expert bytes are not evenly divisible")
        split.append(dict(stage=i, layers=[left, right], dense_bytes=dense,
                          expert_bytes=experts, edge_bytes=peripherals,
                          projected_weights_per_rank_conservative_bytes=dense + peripherals + experts // (ep * etp)))
        cursor = right
    require(cursor == len(layer_bytes), "Pipeline layout omits source layers")
    microbatches = global_batch // dp
    return dict(nodes=nodes, world=nodes * 8, tp=tp, pp=pp, dp=dp, ep=ep, etp=etp,
                expert_dp=tp * dp // (ep * etp), global_batch=global_batch, microbatch=1,
                microbatches=microbatches, idealized_1f1b_bubble_fraction=(pp - 1) / (microbatches + pp - 1),
                stage_peak_parameter_bytes=max(row["projected_weights_per_rank_conservative_bytes"] for row in split),
                stage_split=split)


def inspect_identity(model, config_sha, index_sha):
    raw_config = (model / "config.json").read_bytes()
    raw_index = (model / "model.safetensors.index.json").read_bytes()
    actual_config, actual_index = digest(raw_config), digest(raw_index)
    require((not config_sha or config_sha == actual_config) and (not index_sha or index_sha == actual_index),
            "Checkpoint config or index differs from the pinned source")
    cfg, idx = read_json(raw_config), read_json(raw_index)
    require(all(cfg.get(k) == value for k, value in MODEL.items()) and cfg.get("torch_dtype") == "bfloat16"
            and cfg.get("architectures") == ["Qwen3MoeForCausalLM"] and not cfg.get("quantization_config")
            and cfg.get("tie_word_embeddings") is False, "Expected the original unquantized Qwen3 MoE architecture")
    return actual_config, actual_index, idx


def inspect_weights(model, config_sha=None, index_sha=None):
    actual_config, actual_index, idx = inspect_identity(model, config_sha, index_sha)
    mapping = idx["weight_map"]
    names = sorted(set(mapping.values()))
    require(len(names) == 118 and all(SHARD.fullmatch(name) for name in names)
            and {int(SHARD.fullmatch(name)[1]) for name in names} == set(range(1, 119)), "Missing or foreign shard")
    layer_bytes = [Counter() for _ in range(MODEL["num_hidden_layers"])]
    projections = [set() for _ in layer_bytes]
    edges, count, all_seen = Counter(), Counter(), set()
    file_bytes = payload_bytes = header_bytes = 0
    headers = {}
    for name in names:
        path = (model / name).resolve(strict=True)
        require(path.is_relative_to(model), f"Shard path escapes the model root: {name}")
        records, size, raw_header_size, pin = header(path)
        file_bytes += size
        header_bytes += raw_header_size
        headers[name] = pin
        for tensor, entry in records.items():
            require(mapping.get(tensor) == name and tensor not in all_seen, f"Unexpected tensor mapping: {tensor}")
            all_seen.add(tensor)
            start, end = entry["data_offsets"]
            width = end - start
            payload_bytes += width
            count[entry["dtype"]] += 1
            if tensor in EDGE:
                edges[EDGE[tensor]] += width
                continue
            match = LAYERS.fullmatch(tensor)
            require(match and int(match[1]) < len(layer_bytes), f"Unknown partition placement for {tensor}")
            layer, key = int(match[1]), match[2]
            if key.startswith("mlp.experts."):
                expert = EXPERT.fullmatch(key)
                require(expert and int(expert[1]) < MODEL["num_experts"], f"Unexpected expert parameter {tensor}")
                projections[layer].add((int(expert[1]), expert[2]))
                expected_shape = [4096, 1536] if expert[2] == "down" else [1536, 4096]
                require(entry["shape"] == expected_shape, f"Expert dimensions differ for {tensor}")
                layer_bytes[layer]["experts"] += width
            else:
                layer_bytes[layer]["dense"] += width
    expected = {(i, proj) for i in range(MODEL["num_experts"]) for proj in ("gate", "up", "down")}
    require(all_seen == mapping.keys() and EDGE.keys() <= all_seen and all(x == expected for x in projections)
            and idx["metadata"]["total_size"] == payload_bytes, "Incomplete index or expert coverage")
    layouts = [
        stages(layer_bytes, edges, nodes=16, tp=4, pp=4, dp=8, ep=8, etp=1),
        stages(layer_bytes, edges, nodes=24, tp=4, pp=6, dp=8, ep=8, etp=1),
        stages(layer_bytes, edges, nodes=28, tp=4, pp=7, dp=8, ep=8, etp=1),
        stages(layer_bytes, edges, nodes=32, tp=1, pp=32, dp=8, ep=1, etp=1),
        stages(layer_bytes, edges, nodes=32, tp=4, pp=8, dp=8, ep=8, etp=1),
        stages(layer_bytes, edges, nodes=40, tp=4, pp=10, dp=8, ep=8, etp=1),
    ]
    return dict(config_sha256=actual_config, index_sha256=actual_index, model=MODEL, shards=len(names),
                tensors=len(all_seen), dtypes=dict(count), file_bytes=file_bytes, weight_payload_bytes=payload_bytes,
                exact_header_bytes=header_bytes, individual_header_sha256=headers, checkpoint_payload_bytes_read=0,
                layouts=layouts)


def filesystem_providers(project):
    sandbox = project / "containers/dtk26-sandbox-r1"
    sites = {site for pattern in SITES for site in sandbox.glob(pattern)}
    sites.update({project / rel for rel in (
        "results/training-vlm-swift-offline-runtime-v1/site",
        "results/training-qwen-a68952c-swift-initial-CPU-v1/framework",
        "results/training-minicpm-hygon-processor-r2/cpu/runtime-site")})
    packages = {name: [str(site.relative_to(project)) for site in sorted(sites) if (site / rel).is_file()]
                for name, rel in PROVIDERS.items()}
    libs = sorted({str(path) for base in (Path("/opt/dtk"), sandbox / "opt/dtk")
                   for sub in ("lib", "lib64", "rccl/lib", "rocm/lib")
                   for path in (base / sub).glob("librccl.so*") if path.is_file()})
    return dict(kind="filesystem_presence_only", inspected_sites=[str(p.relative_to(project)) for p in sorted(sites)],
                packages=packages, rccl_files=libs)


def zero_card_runtime(model):
    parent, step = os.environ.get("SLURM_JOB_ID", ""), os.environ.get("SLURM_STEP_ID", "")
    require(parent.isdecimal() and step.isdecimal()
            and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0"), "A real zero-card Slurm step is required")
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM
    require(torch.cuda.device_count() == 0 and not torch.distributed.is_initialized(), "Native check must remain CPU-only")
    cfg = AutoConfig.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    require(all(getattr(cfg, key, None) == value for key, value in MODEL.items()), "Loaded provider changed architecture")
    with torch.device("meta"):
        stub = Qwen3MoeForCausalLM(cfg)
    parameters = dict(stub.named_parameters())
    require(all(p.is_meta for p in parameters.values()), "Provider allocated checkpoint tensors")
    inspected = {}
    for dist, name in (("ms-swift", "swift.megatron"), ("megatron-core", "megatron.core"),
                       ("mcore-bridge", "mcore_bridge"), ("megatron-bridge", "megatron.bridge"),
                       ("transformer-engine", "transformer_engine")):
        try:
            version = metadata.version(dist)
        except metadata.PackageNotFoundError:
            version = None
        try:
            import_module(name)
            imported = True
            failure = None
        except Exception as exc:
            imported = False
            failure = f"{type(exc).__name__}: {exc}"[:300]
        inspected[name] = dict(distribution=version, imported=imported, failure=failure)
    return dict(step=f"{parent}.{step}", torch_version=str(torch.__version__), hip=torch.version.hip,
                native_provider_sha256=digest(Path(inspect.getfile(Qwen3MoeForCausalLM)).read_bytes()),
                meta_layers=len(stub.model.layers), meta_parameters=len(parameters),
                meta_parameter_elements=sum(p.numel() for p in parameters.values()), providers=inspected,
                training_ready=False, checkpoint_payload_bytes_read=0, actual_optimizer_updates=0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--config-sha256")
    parser.add_argument("--index-sha256")
    parser.add_argument("--native-zero-card", action="store_true")
    args = parser.parse_args()
    model = args.model.resolve(strict=True)
    if args.native_zero_card:
        require(args.config_sha256 and args.index_sha256, "Pin the original configuration and index before native preflight")
        config_sha, index_sha, _ = inspect_identity(model, args.config_sha256, args.index_sha256)
        result = dict(config_sha256=config_sha, index_sha256=index_sha,
                      native_provider=zero_card_runtime(model))
    else:
        result = inspect_weights(model, args.config_sha256, args.index_sha256)
    if args.project:
        result["filesystem"] = filesystem_providers(args.project.resolve(strict=True))
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
