"""Render a native PEFT target-set proof over frozen AdamW CPU v5."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V5 = HERE.parent / "training-minicpm-off-cp2-adamw-identity-CPU-v5"
V5_BUNDLE = "7fee4528710a2b964c59b20984d40f6c3b99f1b59730660646b067cbcae7f34a"
V5_RENDERED = "eb4f77f1f570d82532d3497bf6e07b5e7d2e735017b2f60fe98aec455f6c7ca3"
OLD_SCOPE = "343db54d994140dc8eb896ce8e953839"


def inventory(files):
    return (json.dumps({name: {"bytes": len(value), "SHA256": sha256(value).hexdigest()}
                       for name, value in files.items()}, sort_keys=True) + "\n").encode()


def frozen():
    path = V5 / "bundle.py"
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != V5_BUNDLE:
        raise ValueError("Frozen v5 bundle changed")
    module = {"__file__": str(path), "__name__": "_frozen_v5"}
    exec(compile(raw, str(path), "exec"), module)
    files = module["sources"]()
    if sha256(inventory(files)).hexdigest() != V5_RENDERED:
        raise ValueError("Frozen v5 rendered inputs changed")
    return files, module["patch"]


def sources():
    files, patch = frozen()
    files["activation.py"] = patch(files["activation.py"], (
        ("import config_identity", "import config_identity\nimport target_semantics"),
        ("output, metadata_binding):", "output, metadata_binding, saved_shapes, saved_config):"),
        ("    opts = []", "    opts, entries = [], []"),
        ('''            actual = frame.f_locals["peft_config"]''', '''            actual = frame.f_locals["peft_config"]
            need(frame.f_locals.get("model") is core, "EXACT_MATCHER_UNIVERSE_IS_PEFT_BASE")
            entries.append((target_semantics.universe(core, need), deepcopy(actual)))'''),
        ('''    need(len(shapes) == report["original_adapter_shape_count"] and
         mapping.pin(sorted(shapes.items())) == report["original_adapter_named_shapes_SHA256"],
         "NATIVE_SWIFT_TRAINING_ADAPTER_NAMES_AND_SHAPES_DIFFER")''',
         '''    need(len(entries) == 1 and len(saved_shapes) == report["original_adapter_shape_count"] == 372,
         "EXACT_SINGLE_PREINJECTION_TARGET_UNIVERSE")
    names, actual_config = entries[0]
    saved_pin = target_regex_identity(saved_config.target_modules)["target_regex_SHA256"]
    actual_pin = target_regex_identity(actual_config.target_modules)["target_regex_SHA256"]
    need(saved_pin == target_semantics.SAVED_TARGET and actual_pin == opts[0]["target_regex"]["target_regex_SHA256"],
         "EXACT_SAVED_AND_CAPTURED_RUNTIME_TARGET_REGEX_IDENTITIES")
    active_config = model.base_model.peft_config["default"]
    matcher_fields = ("target_modules", "exclude_modules", "layers_to_transform", "layers_pattern", "target_parameters")
    need(active_config is model.peft_config["default"]
         and all(getattr(active_config, key, None) == getattr(actual_config, key, None) for key in matcher_fields)
         and not getattr(saved_config, "target_parameters", None) and not getattr(active_config, "target_parameters", None)
         and all(cfg.target_modules != "all-linear" for cfg in (saved_config, active_config)),
         "EXACT_NATIVE_MATCHER_FIELDS_AND_MODULE_ONLY_TARGETS")
    matcher, excluded, matcher_source = target_semantics.native_matcher(model, order, need)
    comparison = target_semantics.compare(names, matcher, excluded, saved_config, active_config,
                    model.base_model.targeted_module_names, saved_shapes, shapes, mapping.pin, need)
    comparison.update(request=report["request"], step=report["step"], matcher_source=matcher_source,
                      saved_regex_SHA256=saved_pin, native_regex_SHA256=actual_pin,
                      native_regex_matches_5620=actual_pin == target_semantics.NATIVE_5620_TARGET,
                      original_5620_native_regex_SHA256=target_semantics.NATIVE_5620_TARGET,
                      original_5620_activation_SHA256=target_semantics.ACTIVATION_5620,
                      original_5620_result_SHA256=target_semantics.RESULT_5620)
    report["target_semantics"] = comparison
    order.put(output / "native-target-semantics.json", comparison)
    target_semantics.accept(comparison, need)'''),
        ("    frozen = create_saved(torch, files, processor.model_info.config, report)",
         "    frozen, saved_shapes = create_saved(torch, files, processor.model_info.config, report)"),
        ("    del frozen", '''    saved_config = frozen.peft_config["default"]
    del frozen'''),
        ("report, output, metadata_binding)", "report, output, metadata_binding, saved_shapes, saved_config)"),
    ))
    files["config_identity.py"] = patch(files["config_identity.py"], (
        ('''    with base_path.open('rb') as stream:
        digest = sha256(stream.read(262145)).hexdigest()
    base_raw = order.read(base_path, digest, 262144)''',
         '''    base_raw = order.read(base_path, "a9f95e1a143b8320cf2e0a3139f29c807d937876591f5fc1ce24fc4fd7833b59",
                          262144, exact=53728)'''),
        ('and row["task_type_matches"] and row["target_regex_matches_saved"],',
         'and row["task_type_matches"] and row["target_regex"] is not None,'),
    ))
    files["probe.py"] = patch(files["probe.py"], (
        ('"config_identity.py", "mapping.py"', '"config_identity.py", "target_semantics.py", "mapping.py"'),
        ("'0add577bbdd140cab531e068439a3f23'}", f"'0add577bbdd140cab531e068439a3f23', {OLD_SCOPE!r}}}"),
        ('("minicpm-cp2-adamw-identity-v5-" + args.request)', '("minicpm-cp2-adamw-identity-v6-" + args.request)'),
        ("    return model\n\n\n\ndef cpu_optimizer(", "    return model, shapes\n\n\n\ndef cpu_optimizer("),
    ))
    files["target_semantics.py"] = (HERE / "target_semantics.py").read_bytes().replace(b"\r\n", b"\n")
    for name, body in files.items():
        compile(body, name, "exec")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sources()
    manifest = inventory(files)
    args.output.mkdir(mode=0o700)
    for name, raw in {**files, "SOURCE_FILES.json": manifest}.items():
        with (args.output / name).open("xb") as stream:
            stream.write(raw)
    print(sha256(manifest).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
