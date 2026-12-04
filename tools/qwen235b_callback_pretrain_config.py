"""Require the installed Megatron callback path and test the no-construction CPU boundary."""

import ast
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from check_primus_dtk_provider import read_pinned

TRAINING_SHA = "d968ef8216f63d6373372190ac895fc905234c116bba3e804d2951876e6ad98c"
ARGUMENTS_SHA = "4abf3e5e5571c5aa025dd8f716f483c6984fa7dbcf89931574d79fed728dc130"
VALIDATOR_SHA = "f7fad20bc0e0cd9ba4b9ba7e70fa1a1b77030dfd020a7edb50b1d3b3aa41ebf6"


def callback_config(args):
    from megatron.training.argument_utils import pretrain_cfg_container_from_args

    config = pretrain_cfg_container_from_args(args, model_cfg=None)
    if config.model is not None:
        raise RuntimeError("The installed Megatron config would silently bypass the original Qwen loader")
    return config


def normalize_cpu_config_args(args, plan, torch, argument_phases):
    """Apply the pinned CPU-safe dtype assignments without GPU-only validate_args."""
    source = read_pinned(Path(argument_phases.__file__), VALIDATOR_SHA)
    validator = next(node for node in ast.parse(source).body
                     if isinstance(node, ast.FunctionDef) and node.name == "validate_args")
    names = {"dtype_map", "map_dtype", "main_grads_dtype", "main_params_dtype", "exp_avg_dtype", "exp_avg_sq_dtype",
        "mamba_inference_conv_states_dtype", "mamba_inference_ssm_states_dtype", "mamba_training_ssm_states_dtype",
        "megatron_fsdp_main_params_dtype", "megatron_fsdp_main_grads_dtype", "megatron_fsdp_grad_comm_dtype"}
    statements = []
    for statement in validator.body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            continue
        target = statement.targets[0]
        name = target.id if isinstance(target, ast.Name) else target.attr if isinstance(target, ast.Attribute) else None
        if name in names:
            statements.append(statement)
    if len(statements) != len(names):
        raise RuntimeError("The pinned GPU-independent dtype projection changed")
    exec(compile(ast.Module(body=statements, type_ignores=[]), str(argument_phases.__file__), "exec"),
         {"torch": torch, "args": args})
    layout = argument_phases.PipelineParallelLayerLayout
    stages = layout.get_num_stages_from_str(args.pipeline_model_parallel_layout)
    if stages != plan["pp"] or args.fp16 or not args.bf16:
        raise ValueError("The actual raw CPU CLI differs in full PP or BF16")
    args.virtual_pipeline_model_parallel_size = None
    args.params_dtype = torch.bfloat16
    if args.grad_reduce_in_bf16:
        args.accumulate_allreduce_grads_in_fp32 = False
    elif args.main_grads_dtype == torch.float32:
        args.accumulate_allreduce_grads_in_fp32 = True
    return sorted(names)


def check_installed_callback(args, plan):
    import torch
    from megatron.core.enums import ModelType
    from megatron.training import argument_utils, arguments, training, utils

    if torch.cuda.device_count() != 0 or any(getattr(args, k, None) is None
            for k in ("num_layers", "pipeline_model_parallel_size", "tensor_model_parallel_size")):
        raise ValueError("This callback-branch interception requires the native CPU parser on zero devices")
    training_raw = read_pinned(Path(training.__file__), TRAINING_SHA)
    args_raw = read_pinned(Path(argument_utils.__file__), ARGUMENTS_SHA)
    projections = normalize_cpu_config_args(args, plan, torch, arguments)

    class StopBeforeProviderConstruction(Exception):
        pass

    events = []

    class BaselineModelConfig:
        def get_builder_cls(self):
            events.append(("default_builder", None))
            raise StopBeforeProviderConstruction

    artificial_model = BaselineModelConfig()
    baseline = argument_utils.pretrain_cfg_container_from_args(args, model_cfg=artificial_model)
    exact = callback_config(args)
    retained = {field.name: getattr(exact, field.name) == getattr(baseline, field.name)
        for field in fields(exact) if field.name != "model"}
    if not retained or not all(retained.values()):
        raise ValueError("A non-model part of the frozen Megatron configuration changed")

    pg = SimpleNamespace(pp=object())

    def expected_callback(**kwargs):
        if kwargs != {"pre_process": True, "post_process": False, "config": None, "pg_collection": pg}:
            raise RuntimeError("The actual get_model stage passed different callback arguments")
        events.append(("supplied_callback", tuple(sorted(kwargs))))
        raise StopBeforeProviderConstruction

    def deny_optimizer(*args, **kwargs):
        events.append(("optimizer_constructed", None))
        raise RuntimeError("A native optimizer must not be constructed in this qualification")

    with patch.multiple(training, get_args=lambda: args, get_timers=lambda: None, get_one_logger=lambda: None,
            has_nvidia_modelopt=False, get_pg_size=lambda group: plan["pp"],
            is_pp_first_stage=lambda group: True, is_pp_last_stage=lambda group: False,
            get_megatron_optimizer=deny_optimizer), patch.object(utils, "start_memory_history_recording", lambda _: None):
        for cfg in (baseline, exact):
            try:
                training.setup_model_and_optimizer(ModelType.encoder_or_decoder, model_provider_func=expected_callback,
                    cfg_container=cfg, pg_collection=pg)
            except StopBeforeProviderConstruction:
                continue
            raise ValueError("The actual native builder did not reach one of its two entry branches")
    if [label for label, _ in events] != ["default_builder", "supplied_callback"]:
        raise ValueError("Native default config and supplied callback did not select distinct exclusive branches")
    return {"actual_native_setup_model_and_optimizer": True, "actual_native_get_model": True,
        "unchanged_non_model_config_fields": sorted(retained), "baseline_bypasses_callback": True,
        "fixed_invokes_supplied_callback": True, "native_callback_args": list(events[-1][1]),
        "training_py_sha256": sha256(training_raw).hexdigest(),
        "argument_utils_py_sha256": sha256(args_raw).hexdigest(), "arguments_py_sha256": VALIDATOR_SHA,
        "actual_projected_dtype_assignments": projections, "full_gpu_validator_exercised": False,
        "model_constructed": False, "optimizer_constructed": False, "checkpoint_payload_bytes_read": 0,
        "optimizer_updates": 0}
