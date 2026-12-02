"""Align the Gemma HOST output directory with the frozen compute worker."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


SOURCE_PIN = "4258ad337aa513e2f91a405142486552af0766926a3e371a8dc821a63b685f6b"
MANIFEST = "SOURCE_FILES.json"
HOST = "keeper.py"
OLD_SCOPE = '"training-gemma-vizwiz-cp4-resume5-"'
COMPUTE_SCOPE = '"training-gemma-vizwiz-cp5-resume5-"'


def pin(data):
    return {"bytes": len(data), "SHA256": sha256(data).hexdigest()}


def render(raw):
    if pin(raw)["SHA256"] != SOURCE_PIN:
        raise ValueError("Expected the frozen, disabled Gemma keeper")
    with ZipFile(BytesIO(raw)) as archive:
        manifest = json.loads(archive.read(MANIFEST))
        if set(archive.namelist()) != {MANIFEST, *manifest}:
            raise ValueError("Source packet members differ")
        files = {name: archive.read(name) for name in manifest}
    if any(pin(data) != manifest[name] for name, data in files.items()):
        raise ValueError("Source digest differs")

    host = files[HOST].decode()
    if host.count(OLD_SCOPE) != 1 or COMPUTE_SCOPE.encode() not in files["compute/worker.py"]:
        raise ValueError("Expected one HOST output namespace and its matching compute consumer")
    files[HOST] = host.replace(OLD_SCOPE, COMPUTE_SCOPE).encode()
    compile(files[HOST], HOST, "exec")
    manifest[HOST] = pin(files[HOST])
    updated = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(MANIFEST, updated)
        for name, data in sorted(files.items()):
            archive.writestr(name, data)
    return output.getvalue(), pin(updated)["SHA256"]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    raw, manifest = render(args.source.read_bytes())
    with args.destination.open("xb") as stream:
        stream.write(raw)
    print(json.dumps(dict(packet=pin(raw), manifest_SHA256=manifest), sort_keys=True))
