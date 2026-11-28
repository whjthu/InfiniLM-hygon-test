"""Render the narrow native metadata binding over exact CPU diagnostic v3."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "training-minicpm-off-cp2-adamw-identity-CPU-v3"
V3_BUNDLE = "90fa9d59be50f244703a27dca36c69f90bbc418eeb3c0ea0945c75b4bf51e572"
OLD_REQUEST = "87b04cfc46ce4002a2d37ceb3fdb7fd0"
OLD_RESULT = "5ff6c16d0c0efdf1423fdc5b5ff3c615d9c5d055cb046a31b728cc48a260de3f"


def sources():
    path = V3 / "bundle.py"
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != V3_BUNDLE:
        raise ValueError("Frozen v3 bundle changed")
    scope = {"__name__": "_frozen_v3", "__file__": str(path)}
    exec(compile(raw, str(path), "exec"), scope)
    files = scope["sources"]()
    patch = scope["patch"]
    files["activation.py"] = patch(files["activation.py"], (
        ("import providers", "import providers\nimport projection"),
        ("def native_training_copy(torch, model_class, processor, parsed, config, report, output):",
         "def native_training_copy(torch, model_class, processor, parsed, config, report, output, metadata_binding):"),
        ("        core.requires_grad_(False)",
         """        core.requires_grad_(False)
        projection.bind_native(core, torch, model_class, processor, metadata_binding)
        report["actual_meta_model_metadata_projected"] = True"""),
        ("def training_model(torch, files, processor, parsed, args, report, output, validate, create_saved):",
         "def training_model(torch, files, processor, parsed, args, report, output, validate, create_saved, metadata_binding):"),
        ("return native_training_copy(torch, model_class, processor, parsed, config, report, output)",
         "return native_training_copy(torch, model_class, processor, parsed, config, report, output, metadata_binding)"),
    ))
    files["probe.py"] = patch(files["probe.py"], (
        ("import activation", "import activation\nimport projection"),
        ('{"probe.py", "activation.py", "mapping.py", "order.py", "providers.py"}',
         '{"probe.py", "activation.py", "projection.py", "mapping.py", "order.py", "providers.py"}'),
        ("'3adf3f1486754df68b50f71fa2f0baec'}", f"'3adf3f1486754df68b50f71fa2f0baec', {OLD_REQUEST!r}}}"),
        ('''    base, processor = get_model_processor(str(order.PROCESSOR), model_type="minicpmv4_6", load_model=False,
       download_model=False, device_map="cpu", attn_impl="sdpa", torch_dtype=torch.bfloat16)''',
         '    base, processor, metadata_binding = projection.observe_processor(get_model_processor, torch, report)'),
        ("                                    cpu_model)", "                                    cpu_model, metadata_binding)"),
        ('("minicpm-cp2-adamw-identity-v3-" + args.request)', '("minicpm-cp2-adamw-identity-v4-" + args.request)'),
        ("                  production_identity_gate_changed=False,",
         f"                  original_5606_result_SHA256={OLD_RESULT!r},\n                  production_identity_gate_changed=False,"),
    ))
    files["projection.py"] = (HERE / "projection.py").read_bytes().replace(b"\r\n", b"\n")
    for name, body in files.items():
        compile(body, name, "exec")
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    files = sources()
    manifest = (json.dumps({name: {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}
                             for name, raw in files.items()}, sort_keys=True) + "\n").encode()
    args.output.mkdir(mode=0o700)
    for name, raw in {**files, "SOURCE_FILES.json": manifest}.items():
        with (args.output / name).open("xb") as stream:
            stream.write(raw)
    print(sha256(manifest).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
