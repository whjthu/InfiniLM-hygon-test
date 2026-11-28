"""Project exactly the verified registered Swift metadata onto the real meta base."""
import ast
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
import inspect
from pathlib import Path
import sys

import mapping
import order

need = mapping.need
ROOT = order.SWIFT / "model"
SWIFT_FILES = {
    "__init__.py": "b1ced567b8feec779f9c0f81ea3680cfc81d7a8e4d64888ffd3cab177e232822",
    "register.py": "513778a52e9ade5cd2c92babd0b84c0192334928e242d332ec32c179489e4b41",
    "model_meta.py": "78e73070ab92a352ad1ebf34580d2e090a460c95e4661c8722203e50310bf9a9",
    "models/minicpm.py": "35bb0fe0d7a5ef37ff3d42de6eae428ccaa67be480771cec05196ab4dd71f8a4",
}
TUNER_SHA = "eaccb40ba11e132d647022d940ab6f396a36ac3227640be536fb0510a9e89fe8"
PRIOR_STEP_SOURCE = "fdf515537436a22864bddded28a52a3367fad85b4499a0b60c300cf0e55e43f7"
PRIOR_TUNER_SOURCE = "1e6bdf14bb8a0699adbf2a1e03cf212431be34c4ec5993dea824f8cffdee8ce9"
MODEL_ATTRIBUTES = ((351, "model.model_info", "self.model_info"),
                    (352, "model.model_meta", "self.model_meta"),
                    (353, "model.model_dir", "model_dir"))
PROCESSOR_ATTRIBUTES = ((385, "tokenizer.model_info", "self.model_info"),
                        (386, "tokenizer.model_meta", "self.model_meta"))


@dataclass(frozen=True)
class NativeBinding:
    model_info: object
    model_meta: object
    model_dir: str


def member(block, cls, name):
    scope = next(node for node in block.body if isinstance(node, ast.ClassDef) and node.name == cls)
    return next(node for node in scope.body if isinstance(node, ast.FunctionDef) and node.name == name)


def exact_assignments(code, cls, method, desired):
    method = member(ast.parse(code), cls, method)
    expected_lhs = {lhs for _, lhs, _ in desired}
    rows = []
    for node in ast.walk(method):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                candidate = ast.unparse(target)
                if candidate in expected_lhs:
                    rows.append((node.lineno, candidate, ast.unparse(node.value)))
    need(tuple(sorted(rows)) == desired, "EXACT_PINNED_SWIFT_METADATA_ASSIGNMENTS")


def verified_provider(get_model_processor):
    from swift.model.model_meta import ModelInfo, ModelMeta
    from swift.model.models.minicpm import MiniCPMV4_6Loader

    register = import_module("swift.model.register")
    files = {name: order.read(ROOT / name, pin, 512 << 10) for name, pin in SWIFT_FILES.items()}
    raw = files["register.py"]
    exact_assignments(raw, "ModelLoader", "_postprocess_model", MODEL_ATTRIBUTES)
    exact_assignments(raw, "ModelLoader", "_postprocess_processor", PROCESSOR_ATTRIBUTES)
    exact_assignments(raw, "ModelLoader", "load", ((472, "model_dir", "self.model_info.model_dir"),))
    need(get_model_processor is register.get_model_processor
         and Path(inspect.getsourcefile(get_model_processor)) == ROOT / "register.py"
         and Path(inspect.getsourcefile(register.ModelLoader._postprocess_processor)) == ROOT / "register.py"
         and Path(inspect.getsourcefile(MiniCPMV4_6Loader)) == ROOT / "models/minicpm.py"
         and register.ModelLoader in MiniCPMV4_6Loader.__mro__
         and all(Path(inspect.getsourcefile(cls)) == ROOT/"model_meta.py" for cls in (ModelInfo, ModelMeta)),
         "EXACT_EFFECTIVE_REGISTERED_SWIFT_PROVIDER")
    order.read(order.SWIFT / "pipelines/train/tuner.py", TUNER_SHA, 512 << 10)
    return register.ModelLoader, MiniCPMV4_6Loader, ModelInfo, ModelMeta


def observe_processor(get_model_processor, torch, report):
    base_loader, real_loader, info_type, meta_type = verified_provider(get_model_processor)
    method_code = inspect.unwrap(base_loader._postprocess_processor).__code__
    load_code = inspect.unwrap(base_loader.load).__code__
    real = []
    original_load = []

    def visit(frame, event, arg):
        if event != "return":
            return
        if frame.f_code is method_code:
            real.append((frame.f_locals.get("self"), frame.f_locals.get("tokenizer")))
        if frame.f_code is load_code:
            original_load.append((frame.f_locals.get("self"), frame.f_locals.get("model_dir")))

    previous = sys.getprofile()
    try:
        sys.setprofile(visit)
        model, processor = get_model_processor(str(order.PROCESSOR), model_type="minicpmv4_6", load_model=False,
              download_model=False, device_map="cpu", attn_impl="sdpa", torch_dtype=torch.bfloat16)
    finally:
        sys.setprofile(previous)
    report["actual_original_processor_postprocess_calls"] = len(real)
    report["actual_original_swift_load_calls"] = len(original_load)
    need(model is None and len(real) == len(original_load) == 1, "ONE_ACTUAL_ORIGINAL_PROCESSOR_PATH_WITHOUT_MODEL")
    loader, tokenizer = real[0]
    need(type(loader) is real_loader and tokenizer is not None and tokenizer is processor.tokenizer,
         "ACTUAL_REGISTERED_MINICPM_LOADER_AND_TOKENIZER_IDENTITY")
    info, meta = loader.model_info, loader.model_meta
    need(type(info) is info_type and type(meta) is meta_type
         and info is processor.model_info is tokenizer.model_info and meta is processor.model_meta is tokenizer.model_meta
         and meta.template == "minicpmv4_6" and info.config.model_type == "minicpmv4_6",
         "ACTUAL_SAME_SWIFT_MODEL_META_AND_INFO_OBJECTS")
    raw_dir = getattr(info, "model_dir", None)
    need(original_load[0][0] is loader and original_load[0][1] == raw_dir
         and type(raw_dir) is str and Path(raw_dir) == order.PROCESSOR
         and Path(raw_dir).resolve(strict=True) == Path(raw_dir), "ACTUAL_REGISTERED_PROCESSOR_DIRECTORY")
    report["native_metadata_provider_binding"] = {
        "actual_model_loader_type_SHA256": mapping.pin(real_loader.__module__ + "." + real_loader.__qualname__),
        "actual_model_meta_type_SHA256": mapping.pin(meta_type.__module__ + "." + meta_type.__qualname__),
        "actual_model_info_type_SHA256": mapping.pin(info_type.__module__ + "." + info_type.__qualname__),
        "provider_file_SHA256": SWIFT_FILES,
        "tuner_file_SHA256": TUNER_SHA,
        "registered_tokenizer_and_returned_processor_share_exact_objects": True,
        "model_dir_SHA256": sha256(raw_dir.encode()).hexdigest(),
        "pinned_assignment_projection_count": 3,
        "whole_model_postprocess_executed": False,
    }
    return model, processor, NativeBinding(info, meta, raw_dir)


def bind_native(core, torch, model_class, processor, binding):
    need(type(core) is model_class and isinstance(core, torch.nn.Module)
         and type(core.config) is type(binding.model_info.config)
         and core.config.model_type == binding.model_info.config.model_type
         and binding.model_info is processor.model_info and binding.model_meta is processor.model_meta
         and all(p.device.type == "meta" for p in core.parameters()), "ACTUAL_META_MODEL_AND_PROCESSOR_BINDING")
    # _postprocess_model also initializes parameters, applies ZeRO leaf handling
    # and mutates generation/config state. Only its three proven assignments
    # are needed by the real prepare_adapter on this separate meta instance.
    fields = (("model_info", binding.model_info), ("model_meta", binding.model_meta),
              ("model_dir", binding.model_dir))
    for name, value in fields:
        if hasattr(core, name):
            prior = getattr(core, name)
            equal = prior == value if name == "model_dir" else prior is value
            need(equal, "EXISTING_META_ATTRIBUTE_CONFLICT")
    for name, value in fields:
        setattr(core, name, value)
    need(core.model_info is processor.model_info and core.model_meta is processor.model_meta
         and core.model_dir == binding.model_dir, "EXACT_APPLIED_SWIFT_METADATA_PROJECTION")
