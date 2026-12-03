"""Verify actual GLM-5.3 layer 2 -> layer 3 IndexShare and a frozen-base LoRA update."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path

from check_primus_dtk_provider import read_pinned


LAYERS = (2, 3)
CONFIG = "ca8f2f47b07919a514c0ca223dc2ea2bc7445afaa5ac76c013a3784e096426ca"
INDEX = "5fd47a926aefce0f2c917f42523e5e0f3c87e23e389e767c3681536a62f5cf5e"
MANIFEST = "e80857877b84bf21e90678fc0369dea39959c6f615c55a58359db4746fc073c4"
PROVIDER = "0e0689a786aef2a846c30f77c4c021e1dfd5748dba6f3511b5f61acbde44f7fc"
SHARDS = {
    2: ("model-00038-of-00282.safetensors", "498aabfbd5c4d4613336f89fcf631e8b0c98eeabe2b915a486a15c664a89d6b1"),
    3: ("model-00079-of-00282.safetensors", "0a0b37096311dd229ae04e9ae58fa417cf9b9e6187a0e1971cac3798aad7c18c"),
}


def progress(phase, **metrics):
    print(json.dumps({"phase": phase, **metrics}, sort_keys=True), flush=True)


def read_attention_shards(metadata, archive):
    config = json.loads(read_pinned(metadata / "config.json", CONFIG))
    index = json.loads(read_pinned(metadata / "model.safetensors.index.json", INDEX))["weight_map"]
    manifest = json.loads(read_pinned(metadata / "shard-download-manifest.json", MANIFEST))["assets"]
    archive = archive.resolve(strict=True)
    sources = {}
    for layer, (filename, receipt_sha) in SHARDS.items():
        prefix = f"model.layers.{layer}.self_attn."
        selected = {key.removeprefix(prefix): key for key, shard in index.items() if key.startswith(prefix)
                    and shard == filename}
        if len(selected) != {2: 12, 3: 7}[layer] or sum(k.startswith(prefix) for k in index) != len(selected):
            raise ValueError("The original layer-to-shard mapping does not cover an entire attention component")
        (asset,) = [row for row in manifest if row["filename"] == filename]
        directory = (archive / asset["id"]).resolve(strict=True)
        shard = (directory / filename).resolve(strict=True)
        receipt = json.loads(read_pinned(directory / "receipt.json", receipt_sha))
        if (directory.parent != archive or shard.parent != directory or receipt["state"] != "complete"
                or receipt["verified"] != "publisher_sha256" or receipt["sha256"] != asset["sha256"]
                or shard.stat().st_size != asset["bytes"] or receipt["bytes"] != asset["bytes"]):
            raise ValueError("The original shard lacks its frozen publisher verification and complete length")
        sources[layer] = (shard, selected)
    return config, sources


def exercise(config, sources):
    progress("provider_import_enter")
    import torch
    from torch import nn
    from safetensors import safe_open
    import transformers
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaAttention, GlmMoeDsaRotaryEmbedding

    if transformers.__version__ != "5.15.0":
        raise ValueError("The GLM-5.3 pair uses the previously qualified Transformers 5.15.0 provider")
    read_pinned(Path(inspect.getfile(GlmMoeDsaAttention)), PROVIDER)
    progress("provider_import_passed", version=transformers.__version__)
    cfg = GlmMoeDsaConfig.from_dict(config)
    cfg._attn_implementation = "eager"
    if (tuple(cfg.indexer_types[2:4]), cfg.index_topk, cfg.hidden_size) != (("full", "shared"), 2048, 6144):
        raise ValueError("Wrong original full/shared layer schedule")
    with torch.device("meta"):
        owner, consumer = (GlmMoeDsaAttention(cfg, layer_idx=i) for i in LAYERS)
    if owner.indexer is None or consumer.indexer is not None:
        raise ValueError("Provider did not allocate exactly one full indexer for the pair")
    dtype_count = Counter()
    byte_count = {}
    for layer, block in zip(LAYERS, (owner, consumer), strict=True):
        shard, names = sources[layer]
        shape = {name: tuple(t.shape) for name, t in block.state_dict().items()}
        if shape.keys() != names.keys():
            raise ValueError("The exact provider state and original tensor names differ")
        with safe_open(shard, framework="pt", device="cpu") as reader:
            base = {name: reader.get_tensor(original) for name, original in names.items()}
        for name, tensor in base.items():
            if shape[name] != tuple(tensor.shape) or tensor.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"Unexpected original {layer} tensor shape or dtype: {name}")
            dtype_count[str(tensor.dtype)] += 1
        byte_count[layer] = sum(t.numel() * t.element_size() for t in base.values())
        block.load_state_dict(base, strict=True, assign=True)
        block.requires_grad_(False)
        progress("layer_materialized", layer=layer, tensors=len(base), bytes=byte_count[layer])

    generator = torch.Generator(device="cpu").manual_seed(53023)
    length = 17
    positions = torch.arange(length).reshape(1, -1)
    hidden = torch.randn((1, length, cfg.hidden_size), generator=generator).mul_(0.125).bfloat16()
    rotary = GlmMoeDsaRotaryEmbedding(cfg)(hidden, positions)
    causal = torch.zeros(length, length).masked_fill(torch.ones(length, length, dtype=torch.bool).triu(1), float("-inf"))[None, None]

    def forward_pair():
        first, _, selected = owner(hidden, rotary, causal, position_ids=positions)
        second, probabilities, reused = consumer(hidden + first, rotary, causal, position_ids=positions,
                                                  prev_topk_indices=selected)
        if reused is not selected:
            raise ValueError("The shared layer did not return the original indexer's tensor")
        return first, second, probabilities, selected

    with torch.no_grad():
        first, second, probabilities, selected = forward_pair()
        affected_key = int(probabilities[0, :, -1].float().mean(0).argmax().item())
        replacement = (affected_key + 1) % length
        alternate = selected.clone()
        alternate[:, -1, :] = torch.where(alternate[:, -1, :] == affected_key, replacement, alternate[:, -1, :])
        perturbed, alt_probabilities, returned = consumer(hidden + first, rotary, causal, position_ids=positions,
                                                          prev_topk_indices=alternate)
        shift = (perturbed[:, -1].float() - second[:, -1].float()).abs().max().item()
        if returned is not alternate or probabilities[0, :, -1, affected_key].max() <= 0:
            raise ValueError("The selected key did not participate in the native baseline path")
        if shift <= 0 or torch.count_nonzero(alt_probabilities[0, :, -1, affected_key]):
            raise ValueError("Changing the supplied indices did not affect original shared-layer attention")
        try:
            consumer(hidden + first, rotary, causal, position_ids=positions)
        except ValueError as exc:
            if "Shared DSA layers require top-k indices" not in str(exc):
                raise
        else:
            raise ValueError("The explicitly shared layer accepted a missing index-owner input")
    progress("shared_attention_controls_passed", output_delta=shift)

    class Adapter(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.a = nn.Parameter(torch.randn((8, base.in_features), generator=generator).mul_(0.01))
            self.b = nn.Parameter(torch.zeros((base.out_features, 8)))

        def forward(self, value):
            update = torch.nn.functional.linear(torch.nn.functional.linear(value.float(), self.a), self.b)
            return self.base(value) + (2 * update).to(value.dtype)

    frozen = [(p, p._version) for block in (owner, consumer) for p in block.parameters()]
    adapters = []
    for block in (owner, consumer):
        for name in ("q_b_proj", "o_proj"):
            adapter = Adapter(getattr(block, name))
            setattr(block, name, adapter)
            adapters.append(adapter)
    first_adapted, second_adapted, _, selected_adapted = forward_pair()
    if not (torch.equal(first, first_adapted) and torch.equal(second, second_adapted)
            and torch.equal(selected, selected_adapted)):
        raise ValueError("The zero-B initialization changed the original paired outputs")
    loss = second_adapted.float().square().mean()
    if not torch.isfinite(loss):
        raise ValueError("Non-finite component objective")
    progress("adapter_backward_enter", loss=loss.item())
    loss.backward()
    if any(a.b.grad is None or not torch.isfinite(a.b.grad).all() or not a.b.grad.count_nonzero() for a in adapters):
        raise ValueError("Missing finite adapter gradients on the original paired attention path")
    torch.optim.AdamW([x for a in adapters for x in (a.a, a.b)], lr=5e-5).step()
    if any(not torch.isfinite(a.b).all() or not a.b.count_nonzero() for a in adapters):
        raise ValueError("At least one paired attention adapter was not updated")
    if any(p.requires_grad or p.grad is not None or p._version != version for p, version in frozen):
        raise ValueError("A frozen checkpoint parameter was exposed to updating")
    return {"owner": 2, "consumer": 3, "runtime_topk": 2048, "context": length,
            "naturally_pruned_context": False, "natural_owner_indices_reused": True,
            "controlled_index_change_output_max_abs": shift, "missing_owner_indices_rejected": True,
            "source_dtype_counts": dtype_count, "source_bytes_by_layer": byte_count,
            "original_attention_tensors": sum(dtype_count.values()), "zero_adapter_output_identity": True,
            "initial_loss": loss.item(), "adapter_modules_updated": len(adapters), "optimizer_updates": 1,
            "full_model_updates": 0, "mtp_loaded": False}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    opts = parser.parse_args()
    ids = [os.environ.get(key, "") for key in ("SLURM_JOB_ID", "SLURM_STEP_ID")]
    if not all(i.isdigit() for i in ids) or any(os.environ.get(k) != "" for k in (
        "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
    )):
        raise ValueError("Expected the declared numbered zero-GRES CPU scope")
    config, sources = read_attention_shards(opts.metadata, opts.archive)
    print(json.dumps({"slurm_step": ".".join(ids), **exercise(config, sources)}, sort_keys=True))


if __name__ == "__main__":
    main()
