"""Stage exact VizWiz three-step inputs after the two independent zero-card checks."""
from base64 import b64decode
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
RESULTS = ROOT / "results"
INDEX_SCOPE = "88dfd6cec85b4fb391d031d260966208"
SOURCE_STAGE = ROOT / "incoming" / ("gemma-vizwiz-native-index-" + INDEX_SCOPE)
OUT = RESULTS / "vizwiz-three-updates-input-binding-v1-6072-6073"
VIEW = ROOT / "incoming/gemma-vizwiz-train-only-800-v1/train800-swift.jsonl"
ARROW_REQ = "9840521c1d0a44b383805aa1993f175f"
ARROW = RESULTS / ("vizwiz-arrow-v4-" + ARROW_REQ) / ("worker-" + ARROW_REQ) / "vizwiz-native-arrow.private.json"
INDEX = RESULTS / ("gemma-vizwiz-native-index-" + INDEX_SCOPE + "-result") / "native-index.json"
PINS = {
    "arrow": "6b8e52c0a2626c1cefe53d8eadb6ce08c27563d67dcba92f246e6c481a00d967",
    "index": "744858883db9bb1d9ecba2c6f260364d5fda334c005fbac810637778d3dc80ba",
    "prepare": "4230cccaf632dfa4cc6fded3bb52deb7b18c7b81b38cff727252e7dc92b6d4be",
    "runtime_manifest": "3370822a9e1342abb93772f760521a70db122f1056e5abc05befeef360911796",
    "view": "cebeecad13db010a06f2ae7ef48260c6b26cc5ad42ea4993f6b8a60849ce1ad4",
}
STREAMS = ("training-gemma-vizwiz-five-native-input-audit-v1", "training-gemma-vizwiz-reviewed-train-native-v1")


def need(value, error):
    if not value:
        raise ValueError(error)


def digest(raw):
    return sha256(raw).hexdigest()


def read(path, bound, sha=None):
    need(path.is_file() and not path.is_symlink() and path.resolve(strict=True) == path, "CANONICAL_TRAIN_INPUT")
    with path.open("rb") as f:
        raw = f.read(bound + 1)
    need(0 < len(raw) <= bound and (sha is None or digest(raw) == sha), "PINNED_TRAIN_INPUT")
    return raw


def write(path, raw):
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def stage(packet):
    need(set(packet) == {"prepare", "runtime"}, "EXACT_STAGE_PACKET")
    prepare = b64decode(packet["prepare"], validate=True)
    need(digest(prepare) == PINS["prepare"], "EXACT_PUBLISHED_LINEAGE_BUILDER")
    view = read(VIEW, 345722, PINS["view"])
    arrow = json.loads(read(ARROW, 160000, PINS["arrow"]))
    index = json.loads(read(INDEX, 16384, PINS["index"]))
    ns = dict(__name__="_frozen_vizwiz_prepare",
              __file__=str(SOURCE_STAGE / "code/bw1000/training-gemma-vizwiz-two-updates-source-v1/prepare.py"))
    exec(compile(prepare, "prepare.py", "exec"), ns)
    streams = [read(RESULTS / name / "data/train-swift.jsonl", 8192) for name in STREAMS]
    rebuilt, lineage = ns["build_view"](*streams)
    need(rebuilt == view and lineage["view_SHA256"] == index["view_SHA256"] == arrow["view_SHA256"] == PINS["view"],
         "EXACT_SHARED_VIEW")
    line_hashes = lineage["ordered_source_line_SHA256"]
    need(index["schema"] == "gemma-vizwiz-two-updates-native-collator-index-v1"
         and index["published_scope_SHA256"] == lineage["published_scope_SHA256"]
         and index["original_media_pins_checked"] == 12
         and len(index["index"]) == 12
         and set(index["index"].values()) == set(line_hashes) == {x["source_line_SHA256"] for x in lineage["source_rows"]},
         "EXACT_INDEX_AND_SOURCE_ROWS")
    prefixes = arrow["first12_logical_by_rank"]
    need(line_hashes == arrow["physical_source_line_SHA256"] and len(line_hashes) == 800
         and len(prefixes) == 8 and all(len(x) == 12 for x in prefixes)
         and len({value for row in prefixes for value in row}) == 96, "EXACT_ARROW_AND_LINEAGE")
    runtime = {name: b64decode(raw, validate=True) for name, raw in packet["runtime"].items()}
    manifest_raw = runtime.pop("SOURCE_FILES.json")
    need(digest(manifest_raw) == PINS["runtime_manifest"], "EXACT_RENDERED_RUNTIME_MANIFEST")
    manifest = json.loads(manifest_raw)
    need(len(manifest) == 5 and set(manifest) == set(runtime) and
         all(Path(name).name == name and manifest[name] == {"bytes": len(raw), "SHA256": digest(raw)}
             for name, raw in runtime.items()), "EXACT_FIVE_RENDERED_RUNTIME_FILES")
    for name, raw in runtime.items():
        compile(raw, name, "exec")
    lineage_raw = ns["lineage_bytes"](lineage)
    need(len(lineage_raw) <= 100000, "BOUNDED_LINEAGE")
    OUT.mkdir(mode=0o700)
    plugin = OUT / "vlm-runtime"
    plugin.mkdir(mode=0o700)
    for name, raw in {**runtime, "SOURCE_FILES.json": manifest_raw}.items():
        write(plugin / name, raw)
    lineage_path = OUT / "lineage.private.json"
    write(lineage_path, lineage_raw)
    config = dict(dataset_SHA256=PINS["view"], vizwiz_native_arrow=str(ARROW), vizwiz_native_arrow_SHA256=PINS["arrow"],
                  vizwiz_native_index=str(INDEX), vizwiz_native_index_SHA256=PINS["index"],
                  vizwiz_lineage=str(lineage_path), vizwiz_lineage_SHA256=digest(lineage_raw))
    binding = {"config_fields": config, "request": REQUEST, "view_rows": 800, "source_rows": 12,
               "ranks": 8, "rank_prefix_slots": 96, "runtime_files": 5, "runtime_manifest_SHA256": PINS["runtime_manifest"],
               "stage_only": True, "actual_model_loads": 0, "actual_optimizer_updates": 0, "Slurm_calls": 0,
               "GPU": 0, "training_ready": False}
    raw = (json.dumps(binding, sort_keys=True, allow_nan=False) + "\n").encode()
    write(OUT / "input-binding.json", raw)
    return dict(binding, input_binding_SHA256=digest(raw))


if __name__ == "__main__":
    need(os.getuid() == 154459, "EXACT_PROJECT_HOST_OWNER")
    os.umask(0o077)
    try:
        receipt = stage(json.load(sys.stdin))
    except (OSError, ValueError, KeyError) as exc:
        receipt = {"stage_error": type(exc).__name__}
        if isinstance(exc, ValueError) and str(exc).isupper() and len(str(exc)) <= 64:
            receipt["stage_gate"] = str(exc)
    print(json.dumps(dict(request=REQUEST, receipt=receipt), sort_keys=True), flush=True)
