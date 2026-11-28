"""Separate a frozen CP2 adapter's saved state from genuine Swift training activation."""
from copy import deepcopy
from hashlib import sha256
import inspect
import json
from pathlib import Path
import sys

import mapping
import order
import providers

need = mapping.need
CP2_CONFIG_SHA = "331a767f39acd369e92dc24f87286b1d8eb00b3c3525ed91f96a96bc6ea00e31"
PRIOR_REQUEST = "4913a38df321451b85d8d4b5afa24a99"
PRIOR_ROOT = order.R / "results" / ("minicpm-cp2-adamw-identity-" + PRIOR_REQUEST)
PRIOR_RESULT = "92f93b043e938ec73bb0539190bafd4ba95eb34c1f85136dde495e0a5d0502d6"
PRIOR_SAVED = "8e8e2cd3636f014165a374292255f520460dc8ed453d6ca13c90602bf574edd5"


def lora_name(name):
    return ".lora_A." in name or ".lora_B." in name


def partition(model):
    native = [(name, tuple(int(x) for x in param.shape)) for name, param in model.named_parameters()
              if param.requires_grad]
    lora = [value for value in native if lora_name(value[0])]
    other = [value for value in native if not lora_name(value[0])]
    return dict(trainable_count=len(native), lora_trainable_count=len(lora), non_lora_trainable_count=len(other),
                trainable_name_shape_SHA256=mapping.pin(native), lora_name_shape_SHA256=mapping.pin(lora),
                non_lora_name_shape_SHA256=mapping.pin(other), no_trainables=not native)


def verify_old_5530():
    raw = order.read(PRIOR_ROOT / "result.json", PRIOR_RESULT, 65536)
    old = json.loads(raw)
    row = json.loads(order.read(PRIOR_ROOT / "saved-optimizer-projection.json", PRIOR_SAVED, 65536))
    failure = old["failure"]
    need(old["request"] == row["request"] == PRIOR_REQUEST and old["step"] == row["step"] == "1103606.5530"
         and old["passed"] is old["CPU_optimizer_mapping_observed"] is False and row["saved_parameter_counts"] == [372]
         and row["saved_groups_with_explicit_names"] == 0 and row["saved_slot_count"] == 372
         and failure["type"] == "AssertionError" and failure["frames"][-1]["file"] == "minicpm_recipe_contract.py"
         and failure["frames"][-1]["line"] == 10, "EXACT_NATIVE_5530_VALIDATOR_BOUNDARY")
    return row


def saved_configuration(files):
    need(files["adapter_config.json"] == {"bytes": 1230, "SHA256": CP2_CONFIG_SHA}, "EXACT_SAVED_4484_CONFIG_PIN")
    raw = order.read(order.CP2 / "adapter_config.json", CP2_CONFIG_SHA, 65536, exact=1230)
    value = json.loads(raw)
    targets = value["target_modules"]
    need(value["inference_mode"] is True and value["modules_to_save"] in (None, [])
         and type(targets) is list and len(set(targets)) == len(targets) == 143 and value["bias"] == "none"
         and value["task_type"] == "CAUSAL_LM", "EXACT_SAVED_4484_INFERENCE_CONFIGURATION")
    return value


def validate_saved(model, args, validator, report, output):
    observed = partition(model)
    report["saved_adapter_activation"] = observed
    # Execute the precise old validator, then localize its assertion instead of
    # relaxing it. This object will never be passed to the optimizer constructor.
    try:
        validator(model, args, 10822656)
    except AssertionError as exc:
        report["saved_original_validator"] = order.details(exc, "saved_original_validator")
        need(report["saved_original_validator"]["frames"][-1]["file"] == "minicpm_recipe_contract.py"
             and report["saved_original_validator"]["frames"][-1]["line"] == 10,
             "SAVED_REACHED_UNEXPECTED_ORIGINAL_VALIDATOR_ASSERTION")
    else:
        report["saved_original_validator"] = {"passed": True}
    finally:
        order.put(output / "saved-activation.json",
                  {key: report[key] for key in ("saved_adapter_activation", "saved_original_validator")
                   if key in report})
    need(observed["non_lora_trainable_count"] == 0, "SAVED_ADAPTER_HAS_NON_LORA_TRAINABLES")
    need(observed["no_trainables"] and report["saved_original_validator"].get("type") == "AssertionError",
         "SAVED_ACTIVATION_DID_NOT_REPRODUCE_NO_TRAINABLES")


def native_training_copy(torch, model_class, processor, parsed, config, report, output):
    from accelerate import init_empty_weights
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from swift.pipelines.train.tuner import prepare_adapter

    prepare_proof = providers.function_chain(prepare_adapter)
    need(Path(inspect.getsourcefile(prepare_adapter)) == order.SWIFT / "pipelines/train/tuner.py"
         and parsed.tuner_type == "lora" and parsed.tuner_backend == "peft"
         and parsed.freeze_vit is parsed.freeze_aligner is True and parsed.freeze_llm is False
         and parsed.lora_rank == config["r"] == 16 and parsed.lora_alpha == config["lora_alpha"] == 32
         and parsed.lora_dropout == config["lora_dropout"] == .05,
         "EXACT_ORIGINAL_SWIFT_LORA_TRAINING_ARGUMENTS")
    report["actual_swift_prepare_adapter_SHA256"] = mapping.pin(prepare_proof)
    peft = inspect.unwrap(get_peft_model)
    need(peft.__module__ == "peft.mapping_func" and "peft_config" in inspect.signature(peft).parameters,
         "EXACT_NATIVE_PEFT_TRAINING_HELPER")
    source = Path(inspect.getsourcefile(peft)).resolve(strict=True)
    before = source.lstat()
    need(0 < before.st_size <= 256 << 10, "BOUNDED_PEFT_TRAINING_HELPER")
    raw = source.read_bytes()
    report["actual_peft_get_peft_model_file_SHA256"] = sha256(raw).hexdigest()
    order.read(source, report["actual_peft_get_peft_model_file_SHA256"], 256 << 10, exact=before.st_size)
    opts = []

    def watch(frame, event, arg):
        if event == "call" and frame.f_code is peft.__code__:
            actual = frame.f_locals["peft_config"]
            opts.append(dict(is_lora_config=type(actual) is LoraConfig, inference_mode=actual.inference_mode,
                             r=actual.r, alpha=actual.lora_alpha, dropout=actual.lora_dropout,
                             bias=actual.bias, modules_to_save_count=len(actual.modules_to_save or ())))

    parsed.model_meta = processor.model_meta
    with init_empty_weights(include_buffers=True):
        core = model_class(deepcopy(processor.model_info.config))
        core.requires_grad_(False)
        old = sys.getprofile()
        try:
            sys.setprofile(watch)
            model = prepare_adapter(parsed, core, task_type=config["task_type"])
        finally:
            sys.setprofile(old)
    observed = partition(model)
    opts_safe = [{"is_lora_config": row["is_lora_config"], "inference_mode": row["inference_mode"],
                  "modules_to_save_count": row["modules_to_save_count"]} for row in opts]
    report["native_training_adapter_activation"] = observed
    report["actual_peft_training_calls"] = opts_safe
    order.put(output / "native-training-activation.json", {"actual_peft_training_calls": opts_safe,
              "trainability": observed,
              "actual_swift_prepare_adapter_SHA256": report["actual_swift_prepare_adapter_SHA256"],
              "actual_peft_get_peft_model_file_SHA256": report["actual_peft_get_peft_model_file_SHA256"]})
    need(opts == [{"is_lora_config": True, "inference_mode": False, "r": 16, "alpha": 32, "dropout": .05,
                   "bias": "none", "modules_to_save_count": 0}],
         "NATIVE_SWIFT_DID_NOT_CONSTRUCT_ONE_TRAINABLE_PEFT_ADAPTER")
    need(all(p.device.type == "meta" for p in model.parameters()) and model.active_adapter == "default"
         and model.peft_config["default"].inference_mode is False
         and observed["non_lora_trainable_count"] == 0
         and observed["trainable_count"] == observed["lora_trainable_count"] ==
         report["original_adapter_shape_count"] == 372,
         "EXACT_TRAINABLE_META_ADAPTER_AND_NO_NON_LORA")
    shapes = {name: tuple(value.shape) for name, value in get_peft_model_state_dict(model).items()}
    need(len(shapes) == report["original_adapter_shape_count"] and
         mapping.pin(sorted(shapes.items())) == report["original_adapter_named_shapes_SHA256"],
         "NATIVE_SWIFT_TRAINING_ADAPTER_NAMES_AND_SHAPES_DIFFER")
    report["native_training_adapter_names_shapes_match_saved"] = True
    return model


def training_model(torch, files, processor, parsed, args, report, output, validate, create_saved):
    config = saved_configuration(files)
    report["saved_PEFT_config"] = {"SHA256": CP2_CONFIG_SHA, "inference_mode": True,
                                   "target_module_count": 143, "modules_to_save_count": 0}
    old = verify_old_5530()
    need(report["saved_slot_count"] == old["saved_slot_count"] == 372 and
         report["saved_ordered_state_ids_SHA256"] == old["saved_ordered_state_ids_SHA256"],
         "EXACT_SAME_SAVED_5530_OPTIMIZER_ORDER")
    frozen = create_saved(torch, files, processor.model_info.config, report)
    validate_saved(frozen, args, validate, report, output)
    model_class = type(frozen.get_base_model())
    del frozen
    return native_training_copy(torch, model_class, processor, parsed, config, report, output)
