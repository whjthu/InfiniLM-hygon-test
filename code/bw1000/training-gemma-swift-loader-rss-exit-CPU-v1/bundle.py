"""Render the source-only observer and immutable .5358 child closure."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLD = HERE.parent / "training-gemma-usgs72-resume21-cold-cache-v2"
BASE = HERE.parent / "training-gemma-usgs72-resume20to25-supervisor-v1"
PRIOR = HERE.parent / "training-gemma-5372-owned-rss-exit-CPU-v1"
COLD_PIN = "2f523de3e6f927265741cbfe902376af288eb0d00b5ca023ae0041c9e983a51c"
HELPERS = {
    "rss_monitor.py": (BASE / "rss_monitor.py", "464e53ef2d3efbd2610f049758270f79db46f7380956bd2ccfa3d5b3cc16fb49"),
    "owned_processes.py": (BASE / "owned_processes.py", "5a3dd9b7530526f324b230ef0fe5be6ff2953f1331718d6520a1362bca229817"),
    "held_child.py": (BASE / "held_child.py", "06ef9978e7c0957abb2fd0fc6204e16e88a433a966475d53a727bf797ee85351"),
    "identity_probe.py": (PRIOR / "probe.py", "2eba7b9b20c366f8950a259ff6c76fd6e765a6d74cac036a8c4d781f8ca8e572"),
}


def pinned(path, digest, extent=None):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != digest or (extent is not None and len(raw) != extent):
        raise ValueError("Original source identity differs: " + path.name)
    return raw


def sources():
    files = {"observe.py": (HERE / "observe.py").read_bytes().replace(b"\r\n", b"\n")}
    files.update({name: pinned(path, pin) for name, (path, pin) in HELPERS.items()})
    raw = pinned(COLD / "SOURCE_FILES.json", COLD_PIN)
    files["cold/SOURCE_FILES.json"] = raw
    for name, pin in json.loads(raw).items():
        if Path(name).name != name:
            raise ValueError("Unknown frozen cold-cache member")
        files["cold/" + name] = pinned(COLD / name, pin["SHA256"], pin["bytes"])
    for name, data in files.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sources()
    raw = (json.dumps({name: {"SHA256": sha256(body).hexdigest(), "bytes": len(body)} for name, body in files.items()},
                      sort_keys=True) + "\n").encode()
    args.output.mkdir(mode=0o700)
    (args.output / "cold").mkdir(mode=0o700)
    for name, body in {**files, "BUNDLE.json": raw}.items():
        with (args.output / name).open("xb") as output:
            output.write(body)
    print(sha256(raw).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
