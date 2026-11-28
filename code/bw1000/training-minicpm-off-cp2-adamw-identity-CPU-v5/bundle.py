"""Render an exact Swift PEFT construction witness over the frozen CPU diagnostic v4."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V4 = HERE.parent / "training-minicpm-off-cp2-adamw-identity-CPU-v4"
V4_BUNDLE = "110954059d6c537d10d0b8873f9c47be7eedf4a3015b513ce203c8d0224fcbd8"
OLD_REQUEST = "0add577bbdd140cab531e068439a3f23"
OLD_RESULT = "0ec987c78cd98d35852cf6ff02b3e7c644c1cdf9aebbb5496f64d16974955317"
OLD_ACTIVATION = "b4f1c322676a90c0dfd30677ac315b29cdf1962faaf6a6f8d14f1df66c050f7e"
PROVIDER_ARCHIVE = "6a5fb547485b8b2f5e0c0afe8032ac8600e50453bb7b41c71b41f00bfca3c87f"


def frozen_sources():
    path = V4 / "bundle.py"
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != V4_BUNDLE:
        raise ValueError("Frozen v4 bundle changed")
    scope = {"__name__": "_frozen_v4", "__file__": str(path)}
    exec(compile(raw, str(path), "exec"), scope)
    return scope["sources"]()


def patch(raw, changes):
    text = raw.decode()
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError("Frozen source anchor differs: " + before[:70])
        text = text.replace(before, after)
    return text.encode()


def sources():
    files = frozen_sources()
    files["activation.py"] = patch(files["activation.py"], (
        ("import projection", "import projection\nimport config_identity"),
        ("    opts = []", """    expected, source_proof = config_identity.resolve(order, prepare_adapter, peft, LoraConfig, need)
    report["native_swift_config_provider"] = source_proof
    opts = []"""),
        ('''            opts.append(dict(is_lora_config=type(actual) is LoraConfig, inference_mode=actual.inference_mode,
                             r=actual.r, alpha=actual.lora_alpha, dropout=actual.lora_dropout,
                             bias=actual.bias, modules_to_save_count=len(actual.modules_to_save or ())))''',
         '''            opts.append(config_identity.observe(actual, expected, LoraConfig, config, target_regex_identity))'''),
        ('''    opts_safe = [{"is_lora_config": row["is_lora_config"], "inference_mode": row["inference_mode"],
                  "modules_to_save_count": row["modules_to_save_count"]} for row in opts]
''', ""),
        ('report["actual_peft_training_calls"] = opts_safe', 'report["actual_peft_training_calls"] = opts'),
        ('{"actual_peft_training_calls": opts_safe,', '''{"actual_peft_training_calls": opts,
              "native_swift_config_provider": source_proof,'''),
        ('''    need(opts == [{"is_lora_config": True, "inference_mode": False, "r": 16, "alpha": 32, "dropout": .05,
                   "bias": "none", "modules_to_save_count": 0}],
         "NATIVE_SWIFT_DID_NOT_CONSTRUCT_ONE_TRAINABLE_PEFT_ADAPTER")''',
         "    config_identity.accept(opts, need)"),
    ))
    files["probe.py"] = patch(files["probe.py"], (
        ('{"probe.py", "activation.py", "projection.py", "mapping.py", "order.py", "providers.py"}',
         '{"probe.py", "activation.py", "projection.py", "config_identity.py", "mapping.py", "order.py", "providers.py"}'),
        ("'87b04cfc46ce4002a2d37ceb3fdb7fd0'}", f"'87b04cfc46ce4002a2d37ceb3fdb7fd0', {OLD_REQUEST!r}}}"),
        ('("minicpm-cp2-adamw-identity-v4-" + args.request)', '("minicpm-cp2-adamw-identity-v5-" + args.request)'),
        ("                  production_identity_gate_changed=False,",
         f"                  original_5609_result_SHA256={OLD_RESULT!r},\n"
         f"                  original_5609_activation_SHA256={OLD_ACTIVATION!r},\n"
         f"                  swift_config_source_archive_SHA256={PROVIDER_ARCHIVE!r},\n"
         "                  production_identity_gate_changed=False,"),
    ))
    files["config_identity.py"] = (HERE / "config_identity.py").read_bytes().replace(b"\r\n", b"\n")
    for name, raw in files.items():
        compile(raw, name, "exec")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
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
