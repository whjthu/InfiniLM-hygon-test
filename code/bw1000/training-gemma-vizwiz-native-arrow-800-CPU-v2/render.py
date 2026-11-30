"""Derive the six-field VizWiz input fix from the original .6039 program."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
V1 = HERE.with_name("training-gemma-vizwiz-native-arrow-800-CPU-v1")
V1_RENDER = "a298f01269fc3de33e3e6d53e1de208f269dd98f37fd5856c5665bc9368b02a5"
V1_DEPLOYMENT = "d0c1a44d8aff36091cd0f2a31d203da1e72f2c1507bac264534e182062221b0f"
TRAIN_SCOPE = HERE.with_name("training-gemma-vizwiz-first-two-updates-v1") / "TRAINING_SCOPE.json"
TRAIN_SCOPE_PIN = "7b494f529c5d202b522fb35cd5cf89af67bb97775534968518aee109668bd9d0"


def digest(raw):
    return sha256(raw).hexdigest()


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError("EXACT_VIZWIZ_V1_ANCHOR")
    return text.replace(before, after, 1)


def members():
    v1_path = V1 / "render.py"
    raw = v1_path.read_bytes()
    if digest(raw) != V1_RENDER:
        raise ValueError("EXACT_ORIGINAL_V1_RENDER_SOURCE")
    spec = importlib.util.spec_from_file_location("vizwiz_arrow_v1", v1_path)
    previous = importlib.util.module_from_spec(spec)
    exec(compile(raw, str(v1_path), "exec"), previous.__dict__)
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "prior"
        if previous.render(out) != V1_DEPLOYMENT:
            raise ValueError("EXACT_ORIGINAL_6039_DEPLOYMENT_BYTES")
        old_manifest = json.loads((out / "SOURCE_FILES.json").read_bytes())
        files = {name: (out / name).read_bytes() for name in old_manifest["files"]}
    frozen = TRAIN_SCOPE.read_bytes()
    if digest(frozen) != TRAIN_SCOPE_PIN:
        raise ValueError("EXACT_ORIGINAL_TRAIN_SCOPE")
    frozen = json.loads(frozen)
    if frozen["role"] != "train" or frozen["view_rows"] != 800 or frozen["source_row_count"] != 12:
        raise ValueError("EXACT_ORIGINAL_TRAIN_SCOPE_DENOMINATOR")
    pins = tuple(row for stream in frozen["existing_frozen_rows"] for row in stream["ordered_line_SHA256"])
    helper = replace((HERE / "raw_row.inc.py").read_text(encoding="utf-8"), "__FROZEN_SOURCE_DIGESTS__", repr(pins)) + chr(10)
    source = files["probe.py"].decode()
    begin = source.index("def view_rows(")
    end = source.index("def validate_processor()", begin)
    source = source[:begin] + helper + "\n\n" + source[end:]
    source = replace(source, "gemma-vizwiz-native-arrow-800-CPU-source-v1", "gemma-vizwiz-native-arrow-800-CPU-source-v2")
    source = replace(source, "args.request not in (SCOPE_REQUEST, INDEPENDENT_REQUEST)",
                     "args.request not in (SCOPE_REQUEST, INDEPENDENT_REQUEST, ROW_SCHEMA_REQUEST, *FAILED_REQUESTS)")
    source = replace(source, 'view_SHA256=VIEW_SHA, passed=False, actual_model_loaded=False, actual_optimizer_updates=0,',
                     'view_SHA256=VIEW_SHA, passed=False, actual_model_loaded=False, actual_optimizer_updates=0,\n'
                     '                   original_failed_step=FAILED_STEP, vizwiz_raw_schema_receipt_SHA256=ROW_SCHEMA_SHA256,')
    source = replace(source, "native_data_source_SHA256=native_route.SOURCES",
                     "vizwiz_raw_schema_receipt_SHA256=ROW_SCHEMA_SHA256,\n"
                     "                     raw_vizwiz_rows_verified=N, native_data_source_SHA256=native_route.SOURCES")
    compile(source, "probe.py", "exec")
    files["probe.py"] = source.encode()
    manifest = {
        "schema": "gemma-vizwiz-native-arrow-800-CPU-source-v2",
        "files": {name: {"bytes": len(value), "SHA256": digest(value)} for name, value in sorted(files.items())},
        "derived_from_manifest_SHA256": V1_DEPLOYMENT,
        "training_scope_SHA256": TRAIN_SCOPE_PIN,
        "structural_readback_request": "03bc993b939141adbe4a93e96ecd9e55",
        "structural_readback_SHA256": "8f069d79463c1ffa5281c434883b71982033f1418a477d2e29e41976a20f1664",
        "original_failed_step": "1103606.6039",
        "training_ready": False,
    }
    files["SOURCE_FILES.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    return files


def render(output):
    files = members()
    output.mkdir(mode=0o700)
    for name, raw in files.items():
        with (output / name).open("xb") as stream:
            stream.write(raw)
    return digest(files["SOURCE_FILES.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(render(parser.parse_args().output))
