"""Change the one stale TrainingArguments provider binding over proven V3."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
V3 = HERE.with_name("training-gemma-vizwiz-native-arrow-800-CPU-v3")
V3_RENDER = "2ec88282dc191261d41702816f04da7c3d49dd54a7db6f0910678ec7a6415cfa"
V3_MANIFEST = "655b34b9343e7904b62e248d41ce823c28ed7b49b8641272688072edc8081228"
FAILED = "8383e23793cb5c22e7fe2b1b16c632cd9610995aee7f9ebbd9923eae30694839"
ORIGINAL = "f755960b733a429688a7ecbbf11f2f51"
INDEPENDENT = "21fb452ec4994580a3a2da2788c6e587"
EVIDENCE = {
    ORIGINAL: ("vizwiz-v4-loaded-provider-zero-card-once-", "01d2604f58cd5af82c9d8ee19b022964799fe1cc305db75ad0d66cd86e9f8dde"),
    INDEPENDENT: ("vizwiz-v4-original-6070-independent-result-and-accounting-", "1ae82ac999e7660bc87fec3d130d632506fddfbfc2225ec6b4a94a09d2d3891d"),
}
OLD_ROUTE_PIN = 'CPU_ARGUMENT_SOURCE=(140158,"67e63d9b8a68a1547c0f3d17eac51034592da669d01cf03b4471b0b77f22a756")'
REPLAY_BLOCK = ("f19cdb27afb645d8896a6c8fc4fc4a3e", ORIGINAL, INDEPENDENT,
                "c026ddc8ce914d8c960ce636bdd037d6", "e99e2a9b128f4e3789f7d2eb8562fae7")


def digest(raw):
    return sha256(raw).hexdigest()


def read(path, pin):
    raw = path.read_bytes()
    if digest(raw) != pin:
        raise ValueError("EXACT_BOUND_SOURCE_OR_RECEIPT")
    return raw


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Original V3 anchor differs {old[:60]}")
    return source.replace(old, new, 1)


def historical():
    receipts = {}
    for request, (prefix, checksum) in EVIDENCE.items():
        packet = json.loads(read(REPO / "local-only" / (prefix + request + ".json"), checksum))
        response = packet["response"]
        if (packet["authority_verified"] is not True or packet["remote_received"] is not True or
            packet["rc"] != 0 or packet["request"] != request or response["request"] != request):
            raise ValueError("EXACT_AUTHENTICATED_PROVIDER_RECEIPTS")
        receipts[request] = response
    original, terminal = receipts[ORIGINAL], receipts[INDEPENDENT]
    worker = original["worker"]
    loaded = worker["loaded"]
    if (terminal["accounting_rows"] != [["1103606.6070", "vizwiz-provider-v4-f755960b733a", "COMPLETED", "0:0",
            "19", "f13r1n15", "cpu=2,mem=8G,node=1", "2026-11-30T11:02:12", "2026-11-30T11:02:31"]]
        or terminal["original"] != ORIGINAL or terminal["worker_passed"] is not True or terminal["terminal_zero_card"] is not True
        or terminal["v3_SHA256"] != V3_MANIFEST or terminal["loaded_SHA256"] != loaded["SHA256"]
        or terminal["target_result_SHA256"] != "c144d69ce251fd9f5b1d76ca14028ade5f55e422efdf3ccc4874dad565e5d60a"
        or original["stdout_SHA256"] != terminal["verified_raw_sha"][0]
        or loaded["path_SHA256"] != digest(b"/minicpm-transformers/transformers/training_args.py")
        or not all(loaded[key] is True for key in ("module_spec_file_identity", "class_source_file_same", "top_level_export_same", "read_only"))
        or worker["passed"] is not True or not worker["parsed"]["use_cpu"] or not worker["parsed"]["bf16"]
        or worker["sampler"]["provider_same_object"] is not True or worker["arrow_loads"] != 0):
        raise ValueError("EXACT_6070_LOADED_NOT_MERELY_MOUNTED")
    return (loaded["bytes"], loaded["SHA256"]), tuple(worker["training_args_MRO"])


def previous_members():
    path = V3 / "render.py"
    raw = read(path, V3_RENDER)
    namespace = {"__name__": "verified_v3_source_renderer", "__file__": str(path)}
    exec(compile(raw, str(path), "exec"), namespace)
    files = namespace["members"]()
    if digest(files["SOURCE_FILES.json"]) != V3_MANIFEST:
        raise ValueError("EXACT_PRESERVED_6042_V3_MANIFEST")
    return files


def members():
    files = previous_members()
    file_pin, mro = historical()
    helper = (HERE / "training_args.inc.py").read_text(encoding="utf-8")
    helper = once(helper, "__EXACT_LOADED_FILE_PIN__", repr(file_pin))
    helper = once(helper, "__EXACT_PARSED_MRO__", repr(mro))
    source = once(files["native_route.py"].decode(), OLD_ROUTE_PIN, helper)
    source = once(source, "    pin(Path(training.__file__).resolve(strict=True),*CPU_ARGUMENT_SOURCE)",
                  '    bind_training_args(training, pin, importlib.import_module("transformers"))')
    source = once(source, '    training=getattr(arg,"training_args",None)',
                  '    training=getattr(arg,"training_args",None)\n'
                  '    verify_parsed_training_args(training, importlib.import_module("transformers.training_args"))')
    files["native_route.py"] = source.encode()
    probe = files["probe.py"].decode()
    probe = once(probe, "gemma-vizwiz-native-arrow-800-CPU-source-v3", "gemma-vizwiz-native-arrow-800-CPU-source-v4")
    probe = once(probe, "REJECTED_V2_REQUEST, *PROVIDER_REQUESTS)", f"REJECTED_V2_REQUEST, *PROVIDER_REQUESTS, *{REPLAY_BLOCK!r})")
    facts = ('training_args_provider_step=native_route.TRAINING_ARGS_QUALIFICATION_STEP,\n'
             '                   training_args_6070_independent_SHA256=native_route.TRAINING_ARGS_INDEPENDENT_RECEIPT_SHA256,\n'
             '                   previous_failed_training_args_step="1103606.6042",')
    probe = once(probe, "independent_zero_GRES_terminal_required=True, training_ready=False)",
                 facts + "\n                   independent_zero_GRES_terminal_required=True, training_ready=False)")
    probe = once(probe, "raw_vizwiz_rows_verified=N,", facts + "\n                     raw_vizwiz_rows_verified=N,")
    files["probe.py"] = probe.encode()
    for name in ("native_route.py", "probe.py"):
        compile(files[name], name, "exec")
    manifest = {
        "schema": "gemma-vizwiz-native-arrow-800-CPU-source-v4",
        "files": {name: dict(bytes=len(raw), SHA256=digest(raw))
                  for name, raw in sorted(files.items()) if name != "SOURCE_FILES.json"},
        "derived_from_manifest_SHA256": V3_MANIFEST,
        "original_failed_step": "1103606.6042", "original_failed_archive_SHA256": FAILED,
        "training_args_provider_step": "1103606.6070",
        "training_args_loaded_source": dict(bytes=file_pin[0], SHA256=file_pin[1]),
        "training_args_evidence_SHA256": {key: value[1] for key, value in EVIDENCE.items()},
        "training_ready": False,
    }
    files["SOURCE_FILES.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = members()
    args.output.mkdir(mode=0o700)
    for name, raw in files.items():
        with (args.output / name).open("xb") as stream:
            stream.write(raw)
    print(digest(files["SOURCE_FILES.json"]))


if __name__ == "__main__":
    main()
