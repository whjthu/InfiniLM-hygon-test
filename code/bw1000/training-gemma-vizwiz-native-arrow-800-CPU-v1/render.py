"""Render the pinned native Swift metadata witness into a new deployment directory."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PINS = {
    "native_route.py": ("code/bw1000/training-internvl-gqa56-native-arrow-CPU-v4/native_route.py", "78c1362fdb756f43ddd349958f395c44fc350e74322d904e13871dc141b61cc2"),
    "lineage.py": ("code/bw1000/training-internvl-gqa56-native-arrow-CPU-v4/lineage.py", "0f78108242123b2c0b79954003b68903def9dcB2dd86a16951a2adc7de012a29".lower()),
    "sampler_v6.py": ("code/bw1000/training-internvl-gqa56-native-sampler-CPU-v6/probe.py", "2896f9f6a30c9855b812b4c788896d861acc5fce485ba87e46aa25d535b00486"),
    "continuous-plan.json": ("code/bw1000/training-gemma-usgs72-fresh-initial-domain25-v1/continuous-plan.json", "12d67618d386b04ac973e59e4580f32e8cb938e77d7322fb2bd5e4c31bf64de7"),
    "MODEL_PROCESSOR_FILES.json": ("code/bw1000/training-gemma-usgs-r46-two-updates-native-v1/MODEL_PROCESSOR_FILES.json", "eaab7b89d89e5cbe27391c3601ab36acfa5aa35f8c0ea18f6f1730d5424d228b"),
}
PLUGIN = "/public/home/aclsylqidf/hygon-inference-refactor-20261014/results/training-gemma-usgs72-fresh-initial-domain25-v1/framework/vlm/plugins/gemma_domain_continuous.py"


def digest(raw):
    return sha256(raw).hexdigest()


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("EXACT_REUSE_SOURCE_ANCHOR")
    return text.replace(old, new, 1)


def adapt(name, raw):
    if not name.endswith(".py"):
        return raw
    source = raw.decode().replace("\r\n", "\n")
    if name == "lineage.py":
        for start, end in (("def check_matrix(", "def shape_messages("),
                           ("def freeze_physical(", "def arrow_projection("),
                           ("def verify_rank(", None)):
            start_at = source.index(start)
            source = source[:start_at] + (source[source.index(end, start_at):] if end else "")
        for old, new in (("N=64", "N=800"), ("ALL_64_PHYSICAL", "ALL_800_PHYSICAL"),
                         ("len(shuffled)==64", "len(shuffled)==N"),
                         ("second.num_rows==64", "second.num_rows==N")):
            source = once(source, old, new)
        begin = source.index("from collections")
        end = source.index("def need(")
        source = ('"""Validate all physical and logical occurrences in Swift native Arrow."""\n'
                  + source[begin:end].replace("from collections import Counter\n", "").split("WORLD=8")[0]
                  + "\n" + source[end:])
    elif name == "native_route.py":
        source = once(source, '"/home/whj/nvidia-baseline/swift_callback_nvidia_baseline_v2.py"', repr(PLUGIN))
        source = once(source, '"nvidia_baseline"', '"gemma_domain_continuous_witness"')
        source = once(source, 'from lineage import ObservedOccurrences, arrow_projection, collate_observed, digest, need, verify_rank',
                      'from lineage import digest, need')
        source = source[:source.index("def observe_rank(")] + source[source.index("def method_globals_are_actual("):]
    elif name == "sampler_v6.py":
        for old, new in (("= 64, 8, 1, 4", "= 800, 8, 1, 4"),
                         ("len(item)==8 and len(set(item))==8", "len(item)==SIZE//WORLD and len(set(item))==SIZE//WORLD"),
                         ('row.get("slots")==8','row.get("slots")==SIZE//WORLD'),
                         ("len(indexed)==8","len(indexed)==SIZE//WORLD")):
            source = once(source, old, new)
    compile(source, name, "exec")
    return source.encode()


def render(output):
    files = {"probe.py": (HERE / "probe.py").read_bytes()}
    for name, (path, wanted) in PINS.items():
        raw = (ROOT / path).read_bytes()
        if digest(raw) != wanted:
            raise ValueError(f"Source pin differs for {name}")
        files[name] = adapt(name, raw)
    manifest = {
        "schema": "gemma-vizwiz-native-arrow-800-CPU-source-v1",
        "files": {name: {"bytes": len(raw), "SHA256": digest(raw)} for name, raw in sorted(files.items())},
        "source_derivation": PINS,
        "training_ready": False,
    }
    output.mkdir(mode=0o700)
    for name, raw in files.items():
        (output / name).write_bytes(raw)
    receipt = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    (output / "SOURCE_FILES.json").write_bytes(receipt)
    return digest(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(render(parser.parse_args().output))
