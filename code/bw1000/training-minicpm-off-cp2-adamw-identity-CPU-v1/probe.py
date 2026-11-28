"""Read original CP2 groups and observe real CPU-native Trainer and Accelerate ordering."""
import argparse
from hashlib import sha256
import importlib.metadata as metadata
import inspect
import io
import json
import os
from pathlib import Path
import re
import signal
import socket
import stat
import sys
import tempfile

import mapping
import order
import providers

HERE = Path(__file__).resolve().parent
V5 = order.R / "results/training-minicpm-off-native-cp3-639a2bd908bc"
V5_REQUEST = "639a2bd908bc4ba181ebd57bad269028"
V5_STAGE_COMPLETE = "163bd88a09d4f30ffa0ae15a7b7fc8d2571fd61692c641794165bc4a04fd343e"
V5_CALLBACK = "6a2c6a926252193442e4098ebb1b36b729f356301c391a8e24f2b2b263c097d7"
VALIDATOR = "56332ff2ad87fb2e21344db9debaa1ebfacb85d119ece268fd955d4305fb2bf8"
SEQ = "28fe9cb927390ad423add8b98411a90fb2d1c801ead124b354802bdd0779ecf6"
OLD = "42a21a5a55d4b108d5d31e80df48b0b0d5e8e0e6fdea9b5961d524b27751ce95"
FIELDS = ("optim", "learning_rate", "weight_decay", "adam_beta1", "adam_beta2", "adam_epsilon")
need = mapping.need


def verified_source(sha):
    mf = json.loads(order.read(HERE / "SOURCE_FILES.json", sha, 8192))
    need(set(mf) == {"probe.py", "mapping.py", "order.py", "providers.py"}, "EXACT_SOURCE_CLOSURE")
    for name, pin in mf.items():
        order.read(HERE / name, pin["SHA256"], 512 << 10, exact=pin["bytes"])


def scope(args):
    step = os.environ.get("SLURM_STEP_ID", "")
    need(sys.platform == "linux" and sys.dont_write_bytecode and os.getuid() == 154459
         and args.parent == os.environ.get("SLURM_JOB_ID") == "1103606" and step.isdecimal()
         and args.node == socket.gethostname().split(".")[0] == "f13r1n19"
         and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
         and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0")
         and all(os.environ.get(key) == "-1" for key in order.MASKS)
         and os.environ.get("SLURM_CPUS_PER_TASK") == "4" and len(os.sched_getaffinity(0)) >= 4
         and re.fullmatch("[0-9a-f]{32}", args.request) and args.request not in {V5_REQUEST, order.OFF_REQUEST}
         and any(f"/job_{args.parent}/step_{step}/" in line + "/" for line in Path("/proc/self/cgroup").read_text().splitlines()),
         "NEW_EXACT_NUMBERED_ZERO_GRES")
    for root in (HERE, order.RUN, order.CP2, V5, order.PROCESSOR, order.SWIFT.parent.parent,
                 Path("/minicpm-transformers"), Path("/wheels/transformers"), Path("/wheels/swift")):
        need(os.statvfs(root).f_flag & os.ST_RDONLY, "PRIVATE_ORIGINAL_READONLY_MOUNTS")
    order.assert_no_device_fd()
    return args.parent + "." + step


def original():
    source = order.read(V5 / "asset-stage-complete.json", V5_STAGE_COMPLETE, 65536)
    stage = json.loads(source)
    need(stage["request"] == V5_REQUEST and stage["stage"]["path"] == str(V5 / "asset-stage-record.json"),
         "EXACT_5517_STAGE_ROUTE")
    bound = json.loads(order.read(V5 / "asset-stage-record.json", stage["stage"]["SHA256"], 2 << 20,
                                   exact=stage["stage"]["bytes"]))
    need(bound["request"] == V5_REQUEST and bound["source_members"]["src/cp3_callback.py"]["SHA256"] == V5_CALLBACK
         and bound["source_members"]["framework/vlm/runtime/minicpm_recipe_contract.py"]["SHA256"] == VALIDATOR,
         "EXACT_5517_OPTIMIZER_GATE_AND_SORTED_VALIDATOR")
    order.read(V5 / "src/cp3_callback.py", V5_CALLBACK, 65536)
    recipe_path = V5 / "framework/vlm/runtime/minicpm_recipe_contract.py"
    raw = order.read(recipe_path, VALIDATOR, 65536)
    local = {"__file__": str(recipe_path)}
    exec(compile(raw, str(recipe_path), "exec"), local)
    envelope = json.loads(order.read(order.RUN / "independent-reload-cp2/result.json", order.RELOAD_PIN))
    order.verify_original_reload(envelope)
    inventory = json.loads(order.read(order.RUN / "continuous-checkpoint-2-files.json", order.INVENTORY_PIN))
    files = inventory["files"]
    need(inventory["global_step"] == 2 and inventory["member_count"] == 14, "ORIGINAL_CP2_STATE_INDEX")
    ready = json.loads(order.read(order.RUN / "asset-stage-complete.json", order.STAGE_PIN))
    prior = json.loads(order.read(order.RUN / "asset-stage-record.json", ready["stage"]["SHA256"],
                                   exact=ready["stage"]["bytes"]))
    plan = json.loads(order.read(order.RUN / "continuous-plan.json", prior["plan"]["SHA256"], exact=prior["plan"]["bytes"]))
    processor = {key: row for key, row in prior["model_files"].items() if key != "model.safetensors"}
    need(len(processor) == 9 and set(processor) == {p.name for p in order.PROCESSOR.iterdir()},
         "EXACT_PROCESSOR_METADATA_ONLY")
    for name, pin in processor.items():
        order.read(order.PROCESSOR / name, pin["SHA256"], 32 << 20, exact=pin["bytes"])
    saved = json.loads(order.read(order.CP2 / "args.json", order.CP2_METADATA["args.json"]["SHA256"], exact=16812))
    return files, plan["command"], saved, local["validate_native_recipe"]


def safe_audit(event, args):
    if event == "socket.connect":
        raise PermissionError("NO_NETWORK_DIAGNOSTIC")
    if event != "open" or not args or not isinstance(args[0], (str, bytes)):
        return
    path = os.fsdecode(args[0])
    if path.startswith(str(order.TRAIN) + "/") or path == str(order.VIEW):
        raise PermissionError("NO_REAL_TRAIN_EXAMPLE_READ")
    if path.startswith(str(order.MODEL) + "/") and re.search(r"\.(?:pt|pth|bin|safetensors)$", path):
        raise PermissionError("NO_BASE_WEIGHT_LOAD")


def safe_member(files, name, cap):
    pin = files[name]
    return order.read(order.CP2 / name, pin["SHA256"], cap, exact=pin["bytes"])


def adapter_shapes(raw):
    need(len(raw) >= 10, "EXACT_ADAPTER_HEADER_BYTES")
    size = int.from_bytes(raw[:8], byteorder="little", signed=False)
    need(0 < size <= 1 << 20 and size + 8 < len(raw), "BOUND_ADAPTER_HEADER")
    def duplicate_check(pairs):
        result = dict(pairs)
        need(len(result) == len(pairs), "DUPLICATE_ADAPTER_HEADER_MEMBER")
        return result
    header = json.loads(raw[8:8+size], object_pairs_hook=duplicate_check)
    shapes = {}
    for name, row in header.items():
        if name == "__metadata__":
            continue
        need(type(name) is str and (".lora_A." in name or ".lora_B." in name)
             and row["dtype"] in ("BF16", "F32", "F16") and type(row["shape"]) is list
             and all(type(n) is int and n > 0 for n in row["shape"]), "EXACT_NATIVE_LORA_HEADER")
        shapes[name] = tuple(row["shape"])
    need(bool(shapes), "NO_SAVED_OPERATOR_TOPOLOGY")
    return shapes


def source_fingerprint(fn, supported):
    filename = Path(inspect.getsourcefile(fn)).resolve(strict=True)
    need(filename in supported, "EXACT_ORIGINAL_TRAINER_METHOD_PROVIDER")
    pin = supported[filename]
    raw = order.read(filename, pin, 512 << 10)
    rows, at = inspect.getsourcelines(fn)
    return {"file_SHA256": sha256(raw).hexdigest(), "body_SHA256": sha256("".join(rows).encode()).hexdigest(),
            "first_line": at}


def current_provider(fn, root):
    path = Path(inspect.getsourcefile(fn)).resolve(strict=True)
    need(path == root or path.is_relative_to(root), "EXACT_ACTIVE_PROVIDER_ALIAS")
    before = path.lstat()
    need(stat.S_ISREG(before.st_mode) and 0 < before.st_size <= 512 << 10, "BOUNDED_CURRENT_PROVIDER_FILE")
    raw = path.read_bytes()
    need(len(raw) == before.st_size, "CURRENT_PROVIDER_EXTENT_CHANGED")
    order.read(path, sha256(raw).hexdigest(), 512 << 10, exact=len(raw))
    rows, at = inspect.getsourcelines(fn)
    return {"file_SHA256": sha256(raw).hexdigest(), "body_SHA256": sha256("".join(rows).encode()).hexdigest(),
            "first_line": at}


def cpu_model(torch, files, config, report):
    from accelerate import init_empty_weights
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    import transformers

    need(config.model_type == "minicpmv4_6" and isinstance(config.architectures, list)
         and len(config.architectures) == 1, "EXACT_TRAINED_MINICPM_MODEL_ARCHITECTURE")
    cls = getattr(transformers, config.architectures[0])
    need(isinstance(cls, type) and issubclass(cls, torch.nn.Module)
         and cls.__module__.startswith("transformers.models.minicpmv4_6."), "EXACT_REGISTERED_MODEL_CLASS")
    report["model_constructor_provider_SHA256"] = mapping.pin(providers.function_chain(cls.__init__))
    report["model_forward_provider_SHA256"] = mapping.pin(providers.function_chain(cls.forward))
    safe_member(files, "adapter_config.json", 65536)
    loconfig = LoraConfig.from_pretrained(order.CP2, local_files_only=True)
    need((loconfig.r, loconfig.lora_alpha, loconfig.lora_dropout) == (16, 32, .05), "EXACT_ORIGINAL_PEFT_ARGUMENTS")
    with init_empty_weights(include_buffers=True):
        before = cls(config)
        before.requires_grad_(False)
        model = get_peft_model(before, loconfig, adapter_name="default")
    need(all(p.device.type == "meta" for p in model.parameters()), "META_TOPOLOGY_NO_PARAMETER_PAYLOAD")
    shapes = adapter_shapes(safe_member(files, "adapter_model.safetensors", 128 << 20))
    current = {name: tuple(value.shape) for name, value in get_peft_model_state_dict(model).items()}
    need(current == shapes, "EXACT_SAVED_ADAPTER_KEY_AND_SHAPE_MAPPING")
    report["original_adapter_shape_count"] = len(shapes)
    report["original_adapter_named_shapes_SHA256"] = mapping.pin(sorted(shapes.items()))
    return model



def cpu_optimizer(torch, model, args, named, report):
    import accelerate
    from accelerate.optimizer import AcceleratedOptimizer
    from swift.trainers import Seq2SeqTrainer

    need(metadata.version("accelerate") == "1.14.0", "EXACT_NATIVE_ACCELERATE_VERSION")
    load = order.resolve_providers()
    order.read(order.SWIFT / "trainers/seq2seq_trainer.py", SEQ, exact=12688)
    source_pins = dict(order.PROVIDERS)
    exact = {source_pins[key][0]: source_pins[key][1] for key in ("mixin", "trainer")}
    exact[order.SWIFT / "trainers/seq2seq_trainer.py"] = SEQ
    need(load["trainer"].Trainer in Seq2SeqTrainer.__mro__, "EXACT_TRANSFORMERS_TRAINER_IN_SWIFT_MRO")
    create = Seq2SeqTrainer.create_optimizer
    selector = Seq2SeqTrainer.get_optimizer_cls_and_kwargs
    providers_tag = {"create": source_fingerprint(create, exact), "optimizer_selection": source_fingerprint(selector, exact)}
    accelerate_root = order.ACCELERATE.parent
    providers_tag["accelerate_prepare"] = current_provider(accelerate.Accelerator.prepare_optimizer, accelerate_root)
    providers_tag["accelerated_optimizer"] = current_provider(AcceleratedOptimizer.__init__, accelerate_root)
    providers_tag["torch_adamw_constructor"] = current_provider(torch.optim.AdamW.__init__, Path(torch.__file__).resolve().parent)
    report["actual_method_providers"] = providers_tag
    accelerator = accelerate.Accelerator(cpu=True, device_placement=False)
    trainer = object.__new__(Seq2SeqTrainer)
    trainer.model = trainer.model_wrapped = model
    trainer.model_accepts_loss_kwargs = False
    trainer.args = args
    trainer.optimizer = None
    trainer.optimizer_cls_and_kwargs = None
    trainer.is_deepspeed_enabled = trainer.is_fsdp_enabled = False
    trainer.accelerator = accelerator
    created = trainer.create_optimizer()
    need(created is trainer.optimizer and created is not None, "EXACT_NATIVE_CREATE_OPTIMIZER_RETURN")
    report["trainer_optimizer_type_SHA256"] = mapping.pin(type(created).__module__ + "." + type(created).__qualname__)
    report["native_is_exact_torch_adamw"] = type(created) is torch.optim.AdamW
    need(type(created) is torch.optim.AdamW and not created.state, "REAL_NATIVE_ADAMW_EMPTY_STATE")
    of_native = mapping.named_groups(created.param_groups, named)
    report["trainer_group_parameter_counts"] = list(map(len, of_native))
    report["trainer_named_group_SHA256"] = mapping.pin(of_native)
    wrapped = accelerator.prepare_optimizer(created, device_placement=False)
    report["accelerate_wrapper_type_SHA256"] = mapping.pin(type(wrapped).__module__ + "." + type(wrapped).__qualname__)
    report["accelerate_wrapper_depth"] = 1 if type(wrapped) is AcceleratedOptimizer else 0
    need(type(wrapped) is AcceleratedOptimizer and wrapped.optimizer is created and wrapped.param_groups is created.param_groups
         and not wrapped.state and accelerator.device.type == "cpu", "REAL_CPU_ACCELERATED_OPTIMIZER_LAYER")
    current_names = mapping.named_groups(wrapped.param_groups, named)
    report["first_diff_wrapper_flattened_names"] = mapping.first_difference(
        [name for group in of_native for name in group], [name for group in current_names for name in group])
    return wrapped.param_groups


def run_probe(output, report, saved_only=False):
    files, command, args_saved, validate = original()
    report["original_cp2_optimizer_file_SHA256"] = files["optimizer.pt"]["SHA256"]
    report["original_cp2_optimizer_bytes"] = files["optimizer.pt"]["bytes"]
    report["original_cp2_args_SHA256"] = files["args.json"]["SHA256"]
    report["original_v5_callback_SHA256"] = V5_CALLBACK
    report["original_v5_named_validator_SHA256"] = VALIDATOR
    sys.addaudithook(safe_audit)
    import torch

    def no_device(*_a, **_k):
        raise PermissionError("NO_GPU_RUNTIME_INITIALIZATION")
    torch.cuda._lazy_init = no_device
    torch.set_num_threads(2)
    order.assert_no_device_fd()
    raw = safe_member(files, "optimizer.pt", 256 << 20)
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    del raw
    saved_groups, saved_shapes = mapping.saved_groups(saved, torch)
    report["saved_parameter_groups"] = len(saved_groups)
    report["saved_parameter_counts"] = [len(row["params"]) for row in saved_groups]
    report["saved_slot_count"] = len(saved_shapes)
    report["saved_ordered_state_ids_SHA256"] = mapping.pin([row["params"] for row in saved_groups])
    report["saved_moment_shape_order_SHA256"] = mapping.pin([[saved_shapes[i] for i in row["params"]] for row in saved_groups])
    report["saved_groups_with_explicit_names"] = sum(row.get("param_names") is not None for row in saved_groups)
    order.put(output / "saved-optimizer-projection.json", report.copy())
    if saved_only:
        need(not torch.cuda.is_initialized(), "CPU_GPU_INIT_FORBIDDEN")
        order.assert_no_device_fd()
        return

    providers.verify_wheels()
    from swift.pipelines.train.sft import SwiftSft
    from swift.model import get_model_processor
    holder = object.__new__(SwiftSft)
    parsed = holder._parse_args(order.cpu_args(command, output))
    args = parsed.training_args
    field_value = lambda obj: obj.value if hasattr(obj, "value") else obj
    need(args.use_cpu is args.bf16 is True and field_value(args.optim) == "adamw_torch"
         and all(field_value(getattr(args, key)) == args_saved[key] for key in FIELDS),
         "EXACT_ORIGINAL_CP2_OPTIMIZER_RECIPE")
    base, processor = get_model_processor(str(order.PROCESSOR), model_type="minicpmv4_6", load_model=False,
       download_model=False, device_map="cpu", attn_impl="sdpa", torch_dtype=torch.bfloat16)
    need(base is None and processor.model_meta.template == "minicpmv4_6", "EXACT_METADATA_ONLY_PROCESSOR")
    model = cpu_model(torch, files, processor.model_info.config, report)
    hook = model.register_forward_pre_hook(lambda *_a: (_ for _ in ()).throw(PermissionError("NO_FORWARD")))
    try:
        validated, _ = validate(model, args, 10822656)
        named = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
        gate_sorted = [name for name, param in validated]
        need(gate_sorted == sorted(n for n, p in named) and len(named) == len(saved_shapes),
             "EXACT_ORIGINAL_VALIDATOR_PARAMETERS_AND_SAVED_TENSOR_COUNT")
        report["native_meta_trainables"] = len(named)
        observed_groups = cpu_optimizer(torch, model, args, named, report)
        report["comparison"] = mapping.project(saved_groups, saved_shapes, observed_groups, named, gate_sorted)
    finally:
        hook.remove()
    need(not torch.cuda.is_initialized() and not torch.distributed.is_initialized(), "NO_NATIVE_GPU_OR_DISTRIBUTED_INIT")
    order.assert_no_device_fd()
    report["CPU_optimizer_mapping_observed"] = True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("request", "node", "parent", "manifest-sha"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--saved-only", action="store_true")
    args = p.parse_args()
    step = scope(args)
    verified_source(args.manifest_sha)
    output = order.R / "results" / ("minicpm-cp2-adamw-identity-" + args.request)
    os.umask(0o077)
    output.mkdir(mode=0o700)
    report = dict(request=args.request, step=step, planned_gpu=0, model_forwards=0, optimizer_steps=0,
                  historical_5517_outcome_SHA256=OLD, historical_5517_live_wrapper_observed=False,
                  historical_saved_index_to_name_unproven=True, CPU_optimizer_mapping_observed=False, passed=False,
                  training_GO=False)
    def alarm(*_unused):
        raise TimeoutError("BOUNDED_ADAMW_IDENTITY_CPU_DIAGNOSTIC")
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(180)
    try:
        with tempfile.TemporaryDirectory(prefix="mini-opt-", dir="/tmp") as tmp:
            cache = Path(tmp)
            for key, directory in (("HF_HOME", "hf"), ("HF_DATASETS_CACHE", "datasets"),
                                   ("MODELSCOPE_CACHE", "ms"), ("HF_MODULES_CACHE", "modules"), ("XDG_CACHE_HOME", "xdg")):
                os.environ[key] = str(cache / directory)
            os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            run_probe(output, report, args.saved_only)
        report["historical_saved_index_to_name_unproven"] = not report.get("comparison", {}).get("serialized_names_confirmed", False)
        report["passed"] = args.saved_only or report["CPU_optimizer_mapping_observed"]
    except BaseException as error:
        report["failure"] = order.details(error, "adamw_identity")
    finally:
        signal.alarm(0)
    pin = order.put(output / "result.json", report)
    print(json.dumps({"request": args.request, "step": step, "passed": report["passed"], "result_SHA256": pin,
                     "saved_parameter_groups": report.get("saved_parameter_groups"),
                     "CPU_optimizer_mapping_observed": report["CPU_optimizer_mapping_observed"],
                     "training_GO": False}, sort_keys=True), flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
