"""Render a narrow v3 regex representation fix over the frozen v2 diagnostic."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "training-minicpm-off-cp2-adamw-identity-CPU-v2"
V2_BUNDLE = "ad06c1a026b9f1950d543c933e627e45c0b307c3a08f82901b40d2937736e0a1"
V2_ACTIVATION = "51f8363bb63022cbca13a036c005b55606720de43a03c140935b116841fc7a05"
OLD_REQUEST = "3adf3f1486754df68b50f71fa2f0baec"
OLD_RESULT = "1e1954a63c3e24eaa0d62cc396004c81013f0fdaf136ce50d4d4155a34d80ffb"


def patch(raw, changes):
    text = raw.decode()
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError("Frozen v2 source anchor differs: " + before[:70])
        text = text.replace(before, after)
    return text.encode()


def sources():
    path = V2 / "bundle.py"
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != V2_BUNDLE:
        raise ValueError("Frozen v2 bundle differs")
    scope = {"__name__": "_frozen_v2", "__file__": str(path)}
    exec(compile(raw, str(path), "exec"), scope)
    files = scope["sources"]()
    if sha256(files["activation.py"]).hexdigest() != V2_ACTIVATION:
        raise ValueError("Frozen v2 activation differs")
    files["activation.py"] = patch(files["activation.py"], (
        ("from pathlib import Path", "from pathlib import Path\nimport re"),
        ('         and type(targets) is list and len(set(targets)) == len(targets) == 143 and value["bias"] == "none"',
         '         and value["bias"] == "none"'),
        ('''    return value


def validate_saved''',
         '''    target_regex_identity(targets)
    return value


def target_regex_identity(value):
    need(type(value) is str and len(value) == 143, "EXACT_SAVED_CP2_TARGET_REGEX_TEXT_TYPE")
    try:
        re.compile(value)
    except re.error:
        raise ValueError("EXACT_SAVED_CP2_TARGET_REGEX_SYNTAX") from None
    raw = value.encode("utf-8")
    return {"target_regex_characters": len(value), "target_regex_utf8_bytes": len(raw),
            "target_regex_SHA256": sha256(raw).hexdigest()}


def verify_peft_target_regex(peft_config, observed):
    actual = target_regex_identity(peft_config.target_modules)
    need(all(observed[key] == item for key, item in actual.items()), "PEFT_PARSED_CP2_TARGET_REGEX_BYTES_DIFFER")
    observed["PEFT_parsed_exact_regex_string"] = True


def validate_saved'''),
        ('''                                   "target_module_count": 143, "modules_to_save_count": 0}''',
         '''                                   "modules_to_save_count": 0, **target_regex_identity(config["target_modules"])}'''),
    ))
    files["probe.py"] = patch(files["probe.py"], (
        ('args.request not in {V5_REQUEST, order.OFF_REQUEST, activation.PRIOR_REQUEST}',
         f'args.request not in {{V5_REQUEST, order.OFF_REQUEST, activation.PRIOR_REQUEST, {OLD_REQUEST!r}}}'),
        ('("minicpm-cp2-adamw-identity-v2-" + args.request)', '("minicpm-cp2-adamw-identity-v3-" + args.request)'),
        ('    loconfig = LoraConfig.from_pretrained(order.CP2, local_files_only=True)',
         '''    loconfig = LoraConfig.from_pretrained(order.CP2, local_files_only=True)
    activation.verify_peft_target_regex(loconfig, report["saved_PEFT_config"])'''),
        ('original_5530_result_SHA256=activation.PRIOR_RESULT,',
         f'original_5530_result_SHA256=activation.PRIOR_RESULT,\n                  original_5579_result_SHA256={OLD_RESULT!r},'),
    ))
    for name, body in files.items():
        compile(body, name, "exec")
    return files


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    files = sources()
    manifest = (json.dumps({name: {"bytes": len(data), "SHA256": sha256(data).hexdigest()}
                             for name, data in files.items()}, sort_keys=True) + "\n").encode()
    args.output.mkdir(mode=0o700)
    for name, body in {**files, "SOURCE_FILES.json": manifest}.items():
        with (args.output / name).open("xb") as stream:
            stream.write(body)
    print(sha256(manifest).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
