"""Render the source-only CP22 guest and independent CPU reader overlay."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PAIR = HERE.with_name("training-hunyuanvideo-t09-cp20-step21-paired-lr-v1") / "pair.py"
PAIR_SHA = "ded2e90a1516b14867e336f96849e1be651d21ab3c805bfa142790712d29ed84"
ACTIVE_PAIR_SHA = "22410de6c4d87231964ab867184032eab3f9e8e212eeca597d1e312f7cc299fd"


def pin(value):
    return dict(bytes=len(value), SHA256=sha256(value).hexdigest())


def members():
    prior = PAIR.read_bytes()
    if pin(prior)["SHA256"] != PAIR_SHA:
        raise ValueError("EXACT_FROZEN_ORIGINAL_PAIR_SOURCE")
    old = b"trace = dict(factor=factor, original_rates=original_rates)"
    if prior.count(old) != 1:
        raise ValueError("EXACT_FROZEN_ORIGINAL_PAIR_SOURCE_ANCHOR")
    active = prior.replace(old, b"trace = dict(factor=factor, original_rates=original_rates, arm=arm, journal=folder)", 1)
    if pin(active)["SHA256"] != ACTIVE_PAIR_SHA:
        raise ValueError("EXACT_ACTUAL_6309_PAIR_HELPER")
    result = {name: (HERE / name).read_bytes() for name in ("guest.py", "promotion.py", "read_cp22.py")}
    result["pair.py"] = active
    for name, raw in result.items():
        compile(raw, name, "exec")
    return result


def render(out):
    files = members()
    manifest = json.dumps(dict(files={name: pin(raw) for name, raw in files.items()}, GPU_GO=False),
                          sort_keys=True, indent=2).encode() + b"\n"
    out.mkdir(mode=0o700)
    for name, raw in {**files, "SOURCE_FILES.json": manifest}.items():
        with (out / name).open("xb") as stream:
            stream.write(raw)
    return dict(members=len(files), manifest_SHA256=pin(manifest)["SHA256"], GPU_GO=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(render(parser.parse_args().out), sort_keys=True))
