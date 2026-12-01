"""Rebuild a source-only launch directory with the three unchanged actual owner members."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


AUX = {
    "base_owner.py": "bc0da69d2981ef50eda2bec0d69a5440876bd5e5bbf35934c16e125a66814d6a",
    "device.py": "bd57e59f04034b9cd9827d21a9993b9dcd4ada717d626115932bf026b7d98ebd",
    "placement.py": "b67c816a308fbf108589e4aa15574c6a9b7b19806d3bd9f7698bf4732e24231c",
}
KNOWN_INSTALLED = "d2eadca8d2caf3256b41498a8d53b2c0750ab91e4534e677fb9d95b669c75712"
RUNTIME_FILES = {"archive.json", "bridge.py", "compare_cp20.py", "derive.py", "input_binding.py",
                 "owner.py", "render_backend.py", "run.py", "verify.py"}


def need(value, reason):
    if not value:
        raise ValueError(reason)


def pin(value):
    return dict(bytes=len(value), SHA256=sha256(value).hexdigest())


def read(path, cap):
    need(path.resolve(strict=True) == path and path.is_file() and 0 < path.stat().st_size <= cap,
         "EXACT_BOUNDED_CANONICAL_SOURCE")
    return path.read_bytes()


def assemble(runtime, runtime_sha, prior, output):
    raw = read(runtime / "SOURCE_FILES.json", 16 << 10)
    need(pin(raw)["SHA256"] == runtime_sha, "EXACT_NEW_LONGRUN_RUNTIME_MANIFEST")
    members = json.loads(raw)
    need(set(members) == RUNTIME_FILES, "EXACT_LONGRUN_RUNTIME_CLOSURE")
    old = read(prior / "FULL_SOURCE_FILES.json", 16 << 10)
    need(pin(old)["SHA256"] == KNOWN_INSTALLED, "EXACT_APPROVED_PRIOR_COMPANION_SOURCE")
    manifest = json.loads(old)
    old_members = manifest["files"] if set(manifest) == {"files"} else manifest
    files = {name: read(runtime / name, 256 << 10) for name in members}
    need(all(pin(data) == members[name] for name, data in files.items()), "EXACT_LONGRUN_SOURCE_BYTES")
    for name, digest in AUX.items():
        data = read(prior / name, 256 << 10)
        need(pin(data) == old_members[name] and pin(data)["SHA256"] == digest, "EXACT_NATIVE_OWNER_COMPANION_BYTES")
        files[name] = data
    new = (json.dumps({name: pin(value) for name, value in files.items()}, indent=2, sort_keys=True) + "\n").encode()
    output.mkdir(mode=0o700)
    for name, raw in {**files, "FULL_SOURCE_FILES.json": new}.items():
        with (output / name).open("xb") as stream:
            stream.write(raw)
    return dict(manifest_SHA256=pin(new)["SHA256"], files=len(files), staged_source_only=True, GPU_GO=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "prior", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--runtime-sha", required=True)
    args = ap.parse_args()
    print(json.dumps(assemble(args.runtime, args.runtime_sha, args.prior, args.output), sort_keys=True, allow_nan=False))
