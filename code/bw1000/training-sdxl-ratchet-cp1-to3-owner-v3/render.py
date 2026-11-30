"""Bind the actual Accelerate image provider without changing SDXL science."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


V2_MANIFEST = "5dfaea0161d80936f700e2eb42b7a5067821f73e3aff264d6c76683199d9d284"
ACCELERATE = "/usr/local/lib/python3.10/dist-packages/accelerate"
ACCELERATE_INIT = "79eabeeaf005b8b0f98dc833610e8c073f33e9653f3630c4ed22c30808052d27"


def pin(raw):
    return dict(bytes=len(raw), SHA256=sha256(raw).hexdigest())


def replace(source, before, after):
    if source.count(before) != 1:
        raise ValueError("EXACT_SDXL_PROVIDER_PATCH_ANCHOR")
    return source.replace(before, after, 1)


def render(prior, out):
    raw = (prior / "SOURCE_FILES.json").read_bytes()
    if sha256(raw).hexdigest() != V2_MANIFEST:
        raise ValueError("EXACT_V2_OWNER_MANIFEST")
    members = json.loads(raw)
    files = {name: (prior / name).read_bytes() for name in members}
    if {k: pin(b) for k, b in files.items()} != members:
        raise ValueError("EXACT_V2_OWNER_MEMBERS")
    host = replace(files["host.py"].decode(), '"sdxl-ratchet-cp1to3-v2-"', '"sdxl-ratchet-cp1to3-v3-"')
    reader = files["reader.py"].decode()
    reader = replace(reader, '(accelerate, "1.14.0", None),',
                     f'(accelerate, "1.14.0", "{ACCELERATE_INIT}"),')
    reader = replace(reader, '        need(path == Path("/training-runtime/site") / package.__name__ / "__init__.py"',
                     '        expected_root = (Path('+repr(ACCELERATE)+') if package is accelerate\n'
                     '                         else Path("/training-runtime/site") / package.__name__)\n'
                     '        need(path == expected_root / "__init__.py"')
    reader = replace(reader, 'path == Path("/training-runtime/site/accelerate") / name',
                     'path == Path('+repr(ACCELERATE)+') / name')
    files.update({"host.py": host.encode(), "reader.py": reader.encode()})
    manifest = (json.dumps({name: pin(body) for name, body in files.items()}, sort_keys=True) + "\n").encode()
    for name, body in files.items():
        if name.endswith(".py"):
            compile(body, name, "exec")
    out.mkdir(mode=0o700)
    for name, body in (*files.items(), ("SOURCE_FILES.json", manifest)):
        with (out / name).open("xb") as stream:
            stream.write(body)
    return sha256(manifest).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(render(args.prior, args.out))
