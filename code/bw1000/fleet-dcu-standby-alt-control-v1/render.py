"""Render the frozen standby bridge for the qualified alternate control host."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


BASE_SHA256 = "2e796e5a136bb7fcac5892b49a34f0fd81fabd1f6f8774945725a0b199e58360"
CONTROL_NODE = "f13r3n13"
TARGET_PARENT = "1194900"
TARGETS = frozenset({"f13r3n09", "f13r3n10"})


def render(base):
    if sha256(base).hexdigest() != BASE_SHA256:
        raise ValueError("published base bridge digest differs")
    anchors = (
        (b'NODE = "f12r2n13"', f'NODE = "{CONTROL_NODE}"'.encode()),
        (b'    children = StandbyChildren()',
         (f'    require(set(inputs["nodes"]) <= frozenset({sorted(TARGETS)!r}) and all(\n'
          f'        value["parent"] == "{TARGET_PARENT}" for value in inputs["nodes"].values()),\n'
          f'        "alternate bridge targets must remain in the same published resource group")\n'
          f'    children = StandbyChildren()').encode()),
    )
    for before, after in anchors:
        if base.count(before) != 1:
            raise ValueError("published bridge anchor differs")
        base = base.replace(before, after)
    compile(base, "<alternate standby control bridge>", "exec")
    return base


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("original", type=Path)
    args.add_argument("output", type=Path)
    args = args.parse_args()
    expected = json.loads(Path(__file__).with_name("CLAIM.json").read_bytes())["bridge_SHA256"]
    rendered = render(args.original.read_bytes())
    if sha256(rendered).hexdigest() != expected:
        raise ValueError("alternate bridge differs from its published claim")
    with args.output.open("xb") as target:
        target.write(rendered)


if __name__ == "__main__":
    main()
