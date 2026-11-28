"""Restore the sole source-proven Swift optimizer callback initialization."""
from importlib import import_module
import inspect
from pathlib import Path

PINS = {
    "trainers/mixin.py": (64818, "6b6de2e7503ce414cb837961e1355be41a56787ecca502e8570bfcfa36c15ab9"),
    "optimizers/__init__.py": (135, "22cf8ce484b126cf305bdcf4f584c778b12189535c607550e1bed1b757f3fa10"),
    "optimizers/mapping.py": (580, "0c3a0dad825a7f62b48822582fb19bb7b72315471d0964278165eac828a763f4"),
    "optimizers/base.py": (2212, "ecaba5a3e1cf8c3bc18bcfbe5856d319e4d228fa77cead7570189bb71b51b25b"),
}


def register_default(trainer, args, registry, factory, need):
    need(trainer.args is args and not hasattr(trainer, "optimizer_callback")
         and args.optimizer is None and args.optim_args is None
         and getattr(args.optim, "value", args.optim) == "adamw_torch"
         and registry.get("default") is factory,
         "EXACT_ORIGINAL_DEFAULT_SWIFT_ADAMW_CALLBACK_SELECTION")
    trainer.optimizer_callback = registry[args.optimizer or "default"](args, trainer)
    callback = trainer.optimizer_callback
    need(type(callback) is factory, "EXACT_SWIFT_DEFAULT_CALLBACK_INSTANCE")
    return callback


def install(trainer, args, create, transformers_trainer, order, need):
    for relative, (size, digest) in PINS.items():
        order.read(order.SWIFT / relative, digest, 256 << 10, exact=size)
    package = import_module("swift.optimizers")
    mapping = import_module("swift.optimizers.mapping")
    base = import_module("swift.optimizers.base")
    for module, relative in ((package, "optimizers/__init__.py"), (mapping, "optimizers/mapping.py"),
                             (base, "optimizers/base.py")):
        need(Path(module.__file__) == order.SWIFT / relative, "EXACT_ACTIVE_SWIFT_OPTIMIZER_PROVIDER")
    create = inspect.unwrap(create)
    factory = base.OptimizerCallback
    callback_method = inspect.unwrap(factory.create_optimizer)
    registry = mapping.optimizers_map
    need(Path(inspect.getsourcefile(create)) == order.SWIFT / "trainers/mixin.py"
         and create.__globals__.get("OptimizerCallback") is factory
         and create.__globals__.get("optimizers_map") is registry
         and package.optimizers_map is registry and package.OptimizerCallback is factory
         and Path(inspect.getsourcefile(callback_method)) == order.SWIFT / "optimizers/base.py"
         and callback_method.__globals__.get("HfTrainer") is transformers_trainer
         and callback_method.__code__.co_firstlineno == 51,
         "EXACT_SWIFT_CALLBACK_MAP_AND_HF_DELEGATE")
    callback = register_default(trainer, args, registry, factory, need)
    return {"selection": "default", "exact_native_callback_class": True,
            "native_callback_class": type(callback).__module__ + "." + type(callback).__qualname__,
            "hf_delegate_verified": True, "native_mixin_registration_line": 87,
            "source_files": {key: {"bytes": size, "SHA256": pin} for key, (size, pin) in PINS.items()}}
