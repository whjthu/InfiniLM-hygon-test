"""Render a diagnostic-only Swift callback initialization over frozen CPU v6."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V6 = HERE.parent / "training-minicpm-off-cp2-adamw-identity-CPU-v6"
V6_BUNDLE = "30c74fec8c567bfdf48b19a9bf3cf83f25790d2b506ab16cb403d7fb8af41b59"
V6_RENDERED = "1b045a01de901f9cee73aa0d31eb5117bd7498dac39fd3d003a797837050765e"
OLD_SCOPE = "6111ebe380c94f5799255444034c2302"
ORIGINAL_RESULT = "f62a68b9c3ddd56f2288b74ecb1491340d74836f1faf977292315993861ad945"
ORIGINAL_TARGETS = "29f95cfc789b7fd4eef5893a78a5fe0085d538242ad370c0716aa46b839d7b07"


def frozen():
    path = V6 / "bundle.py"
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != V6_BUNDLE:
        raise ValueError("Frozen v6 builder changed")
    scope = {"__name__": "_frozen_v6", "__file__": str(path)}
    exec(compile(raw, str(path), "exec"), scope)
    files = scope["sources"]()
    if sha256(scope["inventory"](files)).hexdigest() != V6_RENDERED:
        raise ValueError("Frozen v6 byte closure changed")
    return files, scope["inventory"], scope["frozen"]()[1]


def sources():
    files, inventory, patch = frozen()
    files["probe.py"] = patch(files["probe.py"], (
        ("import activation", "import activation\nimport callback_registration"),
        ('"target_semantics.py", "mapping.py"', '"target_semantics.py", "callback_registration.py", "mapping.py"'),
        ("'343db54d994140dc8eb896ce8e953839'}", f"'343db54d994140dc8eb896ce8e953839', {OLD_SCOPE!r}}}"),
        ('''    trainer.accelerator = accelerator
    created = trainer.create_optimizer()''',
         '''    trainer.accelerator = accelerator
    report["swift_optimizer_callback"] = callback_registration.install(
        trainer, args, create, load["trainer"].Trainer, order, need)
    created = trainer.create_optimizer()'''),
        ('''         and all(field_value(getattr(args, key)) == args_saved[key] for key in FIELDS),''',
         '''         and all(field_value(getattr(args, key)) == args_saved[key] for key in FIELDS)
         and args_saved["optimizer"] is None and args_saved["optim_args"] is None
         and args_saved["optim"] == "adamw_torch",'''),
        ('("minicpm-cp2-adamw-identity-v6-" + args.request)', '("minicpm-cp2-adamw-identity-v7-" + args.request)'),
        ("                  production_identity_gate_changed=False,",
         f"                  original_5623_result_SHA256={ORIGINAL_RESULT!r},\n"
         f"                  original_5623_target_semantics_SHA256={ORIGINAL_TARGETS!r},\n"
         "                  production_identity_gate_changed=False,"),
    ))
    files["callback_registration.py"] = (HERE / "callback_registration.py").read_bytes().replace(b"\r\n", b"\n")
    for name, body in files.items():
        compile(body, name, "exec")
    return files, inventory(files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    files, manifest = sources()
    args.output.mkdir(mode=0o700)
    for name, body in {**files, "SOURCE_FILES.json": manifest}.items():
        with (args.output / name).open("xb") as stream:
            stream.write(body)
    print(sha256(manifest).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
