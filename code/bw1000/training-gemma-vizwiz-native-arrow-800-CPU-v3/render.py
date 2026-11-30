"""Render the isolated .6041 provider identity fix over the original V2 probe."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.with_name("training-gemma-vizwiz-native-arrow-800-CPU-v2")
V2_RENDER = "7ac441a6fa6da2db4053a1feb9632185d550978a925e0fe33d2185487dcd4865"
V2_DEPLOYMENT = "03226c569ec5de693c002e5d2158ab9829b6a7bc0975059fe6ecdf7a0e3e2cd8"
PROVIDER_WITNESS = "abb4735cc8c3eaa8a34950825f9ad06a9726de978b32c1b923421817188b2f83"
FAILED_ARCHIVE = "3abcc7baecf83d57e79a27b66fc354170d940cf586e525d9eb024042803d64c4"


def digest(raw):
    return sha256(raw).hexdigest()


def once(text, before, after):
    if text.count(before) != 1:
        raise ValueError("EXACT_V2_SOURCE_ANCHOR")
    return text.replace(before, after, 1)


def previous_members():
    path = V2 / "render.py"
    raw = path.read_bytes()
    if digest(raw) != V2_RENDER:
        raise ValueError("EXACT_V2_RENDERER_SOURCE")
    spec = importlib.util.spec_from_file_location("vizwiz_arrow_v2", path)
    previous = importlib.util.module_from_spec(spec)
    exec(compile(raw, str(path), "exec"), previous.__dict__)
    files = previous.members()
    if digest(files["SOURCE_FILES.json"]) != V2_DEPLOYMENT:
        raise ValueError("EXACT_6040_V2_DEPLOYMENT_BYTES")
    return files


def members():
    files = previous_members()
    source = files["probe.py"].decode()
    begin = source.index("def provider():")
    end = source.index("def draw(", begin)
    source = source[:begin] + (HERE / "provider.inc.py").read_text(encoding="utf-8") + "\n\n\n" + source[end:]
    source = once(source, "gemma-vizwiz-native-arrow-800-CPU-source-v2", "gemma-vizwiz-native-arrow-800-CPU-source-v3")
    source = once(source, "ROW_SCHEMA_REQUEST, *FAILED_REQUESTS)",
                  "ROW_SCHEMA_REQUEST, *FAILED_REQUESTS, REJECTED_V2_REQUEST, *PROVIDER_REQUESTS)")
    old = "original_failed_step=FAILED_STEP, vizwiz_raw_schema_receipt_SHA256=ROW_SCHEMA_SHA256,"
    extra = "provider_qualification_step=PROVIDER_STEP, provider_readback_SHA256=PROVIDER_READBACK_SHA256,"
    source = once(source, old, old + '\n                   previous_failed_provider_step="1103606.6040", ' + extra)
    source = once(source, "raw_vizwiz_rows_verified=N,", extra + "\n                     raw_vizwiz_rows_verified=N,")
    compile(source, "probe.py", "exec")
    files["probe.py"] = source.encode()
    manifest = {
        "schema": "gemma-vizwiz-native-arrow-800-CPU-source-v3",
        "files": {name: {"bytes": len(raw), "SHA256": digest(raw)}
                  for name, raw in sorted(files.items()) if name != "SOURCE_FILES.json"},
        "derived_from_manifest_SHA256": V2_DEPLOYMENT,
        "original_failed_step": "1103606.6040",
        "original_failed_archive_SHA256": FAILED_ARCHIVE,
        "provider_qualification_step": "1103606.6041",
        "provider_readback_SHA256": PROVIDER_WITNESS,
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
