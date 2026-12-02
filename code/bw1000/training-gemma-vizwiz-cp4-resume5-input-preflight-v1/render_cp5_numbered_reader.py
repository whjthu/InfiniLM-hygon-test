"""Bind the independent Gemma reader to the role names used by the original keeper."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path


SOURCE_SHA = "41f5c438b5287b6626bc65c2532309a1a221a8d19762d0820f4b500cdb357fc6"
BEFORE = b'"gemma-vizwiz-cp5-resume5-" + request[:12] + "-" + role'
AFTER = b'"gemma-vizwiz-cp4-resume5-" + request[:12] + "-" + role'


def render(raw):
    if sha256(raw).hexdigest() != SOURCE_SHA or raw.count(BEFORE) != 1:
        raise ValueError("Expected the exact original CP5 number and role validator")
    updated = raw.replace(BEFORE, AFTER, 1)
    compile(updated, "read_cp5.py", "exec")
    return updated


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    args = ap.parse_args()
    result = render(args.source.read_bytes())
    with args.destination.open("xb") as stream:
        stream.write(result)
    print(sha256(result).hexdigest())
