"""Launch full Qwen3-235B-Instruct-2507 BF16 attention LoRA with local Megatron TP."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
import typing

from check_primus_dtk_provider import read_pinned
from primus_qwen235b_hf_partition import layer_bounds, load_megatron_rank
from qwen235b_frozen_megatron_data import FrozenTokenDataset
from qwen235b_megatron_rank_preflight import verify_live_groups


def verify_runtime_args(args, plan) -> None:
    expected = {
        "num_layers": 94, "hidden_size": 4096, "num_attention_heads": 64, "group_query_attention": True,
        "num_query_groups": 4, "num_experts": 128, "moe_router_topk": 8, "moe_ffn_hidden_size": 1536,
        "ffn_hidden_size": 12288, "kv_channels": 128, "rotary_base": 5_000_000, "untie_embeddings_and_output_weights": True,
        "qk_layernorm": True, "normalization": "RMSNorm", "swiglu": True, "bf16": True, "fp16": False,
        "pipeline_model_parallel_size": plan["pp"], "tensor_model_parallel_size": plan["tp"],
        "expert_model_parallel_size": plan["ep"], "expert_tensor_parallel_size": 1, "context_parallel_size": 1,
        "global_batch_size": plan["global_batch"], "micro_batch_size": plan["micro_batch"],
        "seq_length": plan["sequence_length"], "max_position_embeddings": 262144,
        "calculate_per_token_loss": True, "sequence_parallel": plan["tp"] > 1, "transformer_impl": "local",
        "apply_rope_fusion": False,
        "moe_grouped_gemm": False, "moe_router_pre_softmax": False, "moe_aux_loss_coeff": 0.0,
        "moe_router_load_balancing_type": "none", "attention_dropout": 0.0, "hidden_dropout": 0.0,
        "dataloader_type": "single",
    }
    stage_layout = []
    for rank in range(plan["pp"]):
        start, stop = layer_bounds(plan["pp"], rank)
        stage_layout.append(("E" if rank == 0 else "") + f"t*{stop - start}" + ("L" if rank == plan["pp"] - 1 else ""))
    expected["pipeline_model_parallel_layout"] = "|".join(stage_layout)
    bad = {name: {"actual": getattr(args, name, None), "required": val}
           for name, val in expected.items() if getattr(args, name, None) != val}
    if bad:
        raise ValueError("Native Qwen training args differ from the plan: " + json.dumps(bad, default=str))
    if plan["tp"] * plan["pp"] * plan["dp"] != int(os.environ.get("WORLD_SIZE", "0")):
        raise ValueError("Native WORLD_SIZE differs from the frozen layout")
    if args.train_iters != plan["train_iterations"]:
        raise ValueError("Requested optimizer horizon differs from the frozen technical or formal dose")


def main() -> None:
    parser = ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--qwen-plan", required=True, type=Path)
    parser.add_argument("--qwen-plan-sha256", required=True)
    options, megatron_args = parser.parse_known_args()
    sys.argv = [sys.argv[0], *megatron_args]
    plan = json.loads(read_pinned(options.qwen_plan, options.qwen_plan_sha256))
    checkpoint = Path(plan["checkpoint"]).resolve(strict=True)
    shared = Path(plan["shared_root"]).resolve(strict=True)
    for folder in ("data", "rank_receipt_directory"):
        if not Path(plan[folder]).resolve().is_relative_to(shared):
            raise ValueError(f"{folder} must be under the shared run root")
    # The pinned Megatron release imports Python 3.12's metadata-only decorator.
    if not hasattr(typing, "override"):
        from typing_extensions import override
        typing.override = override
    from megatron.core.enums import ModelType
    import torch
    from megatron.training import pretrain
    from megatron.training.argument_utils import gpt_config_from_args, pretrain_cfg_container_from_args
    from megatron.training.arguments import parse_and_validate_args
    from model_provider import model_provider
    from gpt_builders import gpt_builder
    from primus.backends.megatron.sft.forward_step import create_sft_forward_step
    from primus_qwen235b_local_tp_lora import wrap_qwen_attentions

    args = parse_and_validate_args(args_defaults={"tokenizer_type": "HuggingFaceTokenizer"})
    verify_runtime_args(args, plan)
    if Path(args.tokenizer_model).resolve() != checkpoint:
        raise ValueError("Megatron must use the original Instruct-2507 tokenizer directory")
    start_step = plan["resume_step"]
    if plan.get("technical_no_checkpoint", False):
        if start_step or args.save or args.train_iters != 1:
            raise ValueError("The technical scope permits one fresh update and no checkpoint writes")
    elif not args.save or not Path(args.save).resolve().is_relative_to(shared):
        raise ValueError("The atomic training checkpoint directory must be on shared storage")
    if start_step:
        if not args.load or not args.exit_on_missing_checkpoint:
            raise ValueError("Explicit checkpoint loading and exit-on-missing are required for resume")
        load = Path(args.load).resolve(strict=True)
        if not load.is_relative_to(shared) or (load / "latest_checkpointed_iteration.txt").read_text().strip() != str(start_step):
            raise ValueError("Resume path does not point to the expected native checkpoint step")
    elif args.load or getattr(args, "pretrained_checkpoint", None):
        raise ValueError("Fresh runs load original BF16 partitions directly via the model provider")

    local_models = []
    minimum_free = plan["min_free_device_bytes"]

    def read_device(phase: str) -> dict:
        device = torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(device)
        if free < minimum_free:
            raise RuntimeError(f"Free accelerator memory at {phase} is {free}, below required {minimum_free}")
        return {"device": device, "free_device_bytes": free, "total_device_bytes": total,
                "peak_memory_allocated": torch.cuda.max_memory_allocated(device)}

    def model_on_rank(*args, **kwargs):
        from megatron.core import parallel_state

        before = read_device("provider entry")
        topology = verify_live_groups(tp=plan["tp"], pp=plan["pp"], ep=plan["ep"], ranks_per_node=8)
        if plan["pp"] > 1 and not topology["pipeline_spans_hosts"]:
            raise RuntimeError("This scope requires physical inter-host pipeline communication")
        model = model_provider(gpt_builder, *args, **kwargs)
        if start_step:
            pp_rank = parallel_state.get_pipeline_model_parallel_rank()
            evidence = {"layer_range": layer_bounds(plan["pp"], pp_rank), "restore_step": start_step}
        else:
            evidence = load_megatron_rank(
                model, checkpoint, config_sha=plan["config_sha256"], index_sha=plan["index_sha256"],
                pp=plan["pp"], tp=plan["tp"], ep=plan["ep"], padded_vocab=plan["padded_vocab"],
            )
        trainable = wrap_qwen_attentions(
            model, global_layer_start=evidence["layer_range"][0],
            rank=plan["lora_rank"], alpha=plan["lora_alpha"], seed=plan["seed"],
        )
        evidence["trainable_names"] = trainable
        evidence["native_topology"] = topology
        evidence["memory_before_provider"] = before
        evidence["memory_after_weight_load_and_lora"] = read_device("after local weight load and LoRA")
        if plan.get("technical_no_checkpoint", False):
            names = tuple(name for name in trainable if name.endswith(".lora_b"))
            if any(p.count_nonzero().item() for name, p in model.named_parameters() if name in names):
                raise ValueError("Fresh attention LoRA B is not zero before the technical update")
            local_models.append((model, names))
        path = Path(plan["rank_receipt_directory"]) / f"rank-{int(os.environ['RANK']):04d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as fp:
            json.dump(evidence, fp, sort_keys=True)
            fp.write("\n")
        return model

    def datasets(_num_samples, vp_stage=None):
        del vp_stage
        result = [
            FrozenTokenDataset(Path(plan["data"]), plan["data_receipt_sha256"], split,
                               sequence_length=plan["sequence_length"], vocab_size=plan["padded_vocab"],
                               pad=plan["pad_token_id"])
            for split in ("train", "dev")
        ]
        if result[0].ids & result[1].ids:
            raise ValueError("Training and development sets overlap")
        if args.train_iters * plan["global_batch"] > len(result[0]):
            raise ValueError("Technical prefix cannot be repeated to meet a long-training budget")
        return *result, None

    datasets.is_distributed = True
    config = pretrain_cfg_container_from_args(args, gpt_config_from_args(args))
    pretrain(config, datasets, ModelType.encoder_or_decoder, create_sft_forward_step(), model_provider=model_on_rank)
    if plan.get("technical_no_checkpoint", False):
        if len(local_models) != 1:
            raise ValueError("The technical update must run on exactly one original local stage per rank")
        model, names = local_models[0]
        changed = {}
        for key, param in model.named_parameters():
            if key in names:
                if not torch.isfinite(param).all().item():
                    raise ValueError(f"Non-finite attention adapter after native update: {key}")
                changed[key] = param.count_nonzero().item()
        if set(changed) != set(names) or not any(changed.values()):
            raise RuntimeError("Native train returned without a confirmed nonzero local LoRA update")
        evidence = {"original_model": "Qwen3-235B-A22B-Instruct-2507",
                    "rank": int(os.environ["RANK"]), "updated_B_parameter_nonzeros": changed,
                    "memory_after_update": read_device("after update"), "checkpoint_written": False}
        path = Path(plan["rank_receipt_directory"]) / f"rank-{evidence['rank']:04d}-update.json"
        with path.open("x", encoding="utf-8") as fp:
            json.dump(evidence, fp, sort_keys=True)
            fp.write("\n")


if __name__ == "__main__":
    main()
