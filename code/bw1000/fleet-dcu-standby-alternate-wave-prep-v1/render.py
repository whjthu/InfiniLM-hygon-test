"""Render the existing control bridge for confirmed terminal nodes in a frozen wave."""

from hashlib import sha256
import json
from pathlib import Path


BASE_SHA256 = "2e796e5a136bb7fcac5892b49a34f0fd81fabd1f6f8774945725a0b199e58360"
CONTROL = "f13r3n13"
ANCHOR = b"    children = StandbyChildren()"
ORIGINAL_CONTROL = b'NODE = "f12r2n13"'


def render(base, parent, group, nodes, claim_path=None):
    """Scope the existing bridge to at most four nodes under one parent and group."""
    claim_path = claim_path or Path(__file__).with_name("CLAIM.json")
    claim = json.loads(claim_path.read_bytes())
    allowed = claim["host_targets"].get(parent, {}).get(group, {})
    if (sha256(base).hexdigest() != BASE_SHA256
            or len(nodes) != len(set(nodes)) or not 1 <= len(nodes) <= 4
            or not set(nodes) <= set(allowed)):
        raise ValueError("standby source or frozen wave scope differs")
    if base.count(ANCHOR) != 1 or base.count(ORIGINAL_CONTROL) != 1:
        raise ValueError("published bridge anchors differ")
    selected = sorted(nodes)
    guard = (
        f"    require(0 < len(inputs['nodes']) <= {len(selected)} and "
        f"set(inputs['nodes']) <= {{{', '.join(map(repr, selected))}}} and all(\n"
        f"        value['parent'] == {parent!r} for value in inputs['nodes'].values()),\n"
        "        'alternate control requires the published wave and parent')\n"
    ).encode()
    body = base.replace(ORIGINAL_CONTROL, f'NODE = "{CONTROL}"'.encode()).replace(ANCHOR, guard + ANCHOR)
    compile(body, "<published alternate standby wave>", "exec")
    return body
