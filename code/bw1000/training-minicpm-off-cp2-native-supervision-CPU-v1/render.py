"""Pack the supervision witness and its exact qualified cursor/wheel helpers."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINALS = {
    "order.py": (HERE.parent / "training-minicpm-off-cp2-resume3-order-proof-v3/probe.py",
                 "d3ae5c9ce3fefcb81079003d7e0919cfce80d81ced5d4beb46d086cf0abbf74d"),
    "providers.py": (HERE.parent / "training-minicpm-usgs-native88-CPU-v1/providers.py",
                     "4196a19e4f3fae4eb399ef76f752bbd4f009267abaebd4379237d71373951479"),
}


def files():
    output = {"probe.py": (HERE / "probe.py").read_bytes().replace(b"\r\n", b"\n")}
    for name, (path, pin) in ORIGINALS.items():
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != pin:
            raise ValueError("Frozen provider differs: " + name)
        output[name] = raw
    for name, raw in output.items():
        compile(raw, name, "exec")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    members = files()
    manifest = (json.dumps({name: {"SHA256": sha256(raw).hexdigest(), "bytes": len(raw)}
                for name, raw in members.items()}, sort_keys=True) + "\n").encode()
    args.output.mkdir(mode=0o700)
    for name, raw in {**members, "SOURCE_FILES.json": manifest}.items():
        with (args.output / name).open("xb") as handle:
            handle.write(raw)
    print(sha256(manifest).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
