TRAINING_ARGS_PATH = Path("/minicpm-transformers/transformers/training_args.py")
CPU_ARGUMENT_SOURCE = __EXACT_LOADED_FILE_PIN__
TRAINING_ARGS_MRO = __EXACT_PARSED_MRO__
TRAINING_ARGS_QUALIFICATION_STEP = "1103606.6070"
TRAINING_ARGS_ORIGINAL_RECEIPT_SHA256 = "01d2604f58cd5af82c9d8ee19b022964799fe1cc305db75ad0d66cd86e9f8dde"
TRAINING_ARGS_INDEPENDENT_RECEIPT_SHA256 = "1ae82ac999e7660bc87fec3d130d632506fddfbfc2225ec6b4a94a09d2d3891d"
TRAINING_ARGS_TARGET_RESULT_SHA256 = "c144d69ce251fd9f5b1d76ca14028ade5f55e422efdf3ccc4874dad565e5d60a"


def bind_training_args(training, pin, package, source_from_class=inspect.getsourcefile):
    from dataclasses import is_dataclass
    import os

    origin = Path(training.__file__).resolve(strict=True)
    need(origin == TRAINING_ARGS_PATH and Path(training.__spec__.origin).resolve(strict=True) == origin,
         "EXACT_6070_EFFECTIVE_TRAINING_ARGS_MODULE_ORIGIN")
    pin(origin, *CPU_ARGUMENT_SOURCE)
    need(bool(os.statvfs(origin).f_flag & os.ST_RDONLY), "EXACT_6070_READONLY_TRAINING_ARGUMENTS_ORIGIN")
    cls = training.TrainingArguments
    need(package.TrainingArguments is cls and cls.__module__ == "transformers.training_args" and
         cls.__qualname__ == "TrainingArguments" and Path(source_from_class(cls)).resolve(strict=True) == origin and
         is_dataclass(cls) and "use_cpu" in cls.__dataclass_fields__, "EXACT_6070_EFFECTIVE_TRAINING_ARGUMENTS_CLASS")
    return cls


def verify_parsed_training_args(value, training):
    mro = type(value).__mro__
    names = tuple(f"{cls.__module__}.{cls.__qualname__}" for cls in mro)
    need(training.TrainingArguments in mro and names == TRAINING_ARGS_MRO,
         "EXACT_6070_PARSED_TRAINING_ARGS_MRO_OBJECT_IDENTITY")
