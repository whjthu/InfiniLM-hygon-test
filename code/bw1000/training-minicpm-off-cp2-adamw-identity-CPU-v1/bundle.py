"""Render the preflight package using exact previous provider and cursor helpers."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = {
    "order.py": (HERE.parent / "training-minicpm-off-cp2-resume3-order-proof-v3/probe.py",
                 "d3ae5c9ce3fefcb81079003d7e0919cfce80d81ced5d4beb46d086cf0abbf74d"),
    "providers.py": (HERE.parent / "training-minicpm-usgs-native88-CPU-v1/providers.py",
                     "4196a19e4f3fae4eb399ef76f752bbd4f009267abaebd4379237d71373951479"),
}


def sources():
    files = {name: (HERE / name).read_bytes().replace(b"\r\n", b"\n") for name in ("probe.py", "mapping.py")}
    for name, (path, pin) in PINS.items():
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != pin:
            raise ValueError("Original helper identity changed: " + name)
        files[name] = raw
    for name, raw in files.items():
        compile(raw, name, "exec")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sources()
    mf = (json.dumps({n: {"SHA256": sha256(value).hexdigest(), "bytes": len(value)} for n, value in files.items()},
                     sort_keys=True) + "\n").encode()
    args.output.mkdir(mode=0o700)
    for name, raw in {**files, "SOURCE_FILES.json": mf}.items():
        with (args.output / name).open("xb") as handle:
            handle.write(raw)
    print(sha256(mf).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
