"""Render one standby shard on the qualified alternate control node."""

from hashlib import sha256
import json
from pathlib import Path


BASE_SHA256 = "2e796e5a136bb7fcac5892b49a34f0fd81fabd1f6f8774945725a0b199e58360"
CONTROL_NODE = "f13r3n13"
PARENT = "1103606"
GROUPS = {"T02": "f13r1n12", "T05": "f13r1n19", "T09": "f13r3n14"}


def render(base, group):
    """Keep the published worker path and restrict the target to one resource group."""
    if sha256(base).hexdigest() != BASE_SHA256 or group not in GROUPS:
        raise ValueError("base bridge or standby group differs")
    node = GROUPS[group]
    anchor = b"    children = StandbyChildren()"
    guard = (
        f'    require(set(inputs["nodes"]) == {{{node!r}}} and '
        f'inputs["nodes"][{node!r}]["parent"] == "{PARENT}",\n'
        '        "alternate bridge requires its exact published node and parent")\n'
    ).encode()
    if base.count(anchor) != 1 or base.count(b'NODE = "f12r2n13"') != 1:
        raise ValueError("published bridge anchors differ")
    result = base.replace(b'NODE = "f12r2n13"', f'NODE = "{CONTROL_NODE}"'.encode())
    result = result.replace(anchor, guard + anchor)
    compile(result, "<group-bound alternate standby bridge>", "exec")
    return result


def verified_bridge(base, group, claim_path=None):
    claim_path = claim_path or Path(__file__).with_name("CLAIM.json")
    claim = json.loads(claim_path.read_bytes())
    body = render(base, group)
    target = claim["targets"][group]
    if target["node"] != GROUPS[group] or target["parent"] != PARENT or sha256(body).hexdigest() != target["bridge_SHA256"]:
        raise ValueError("alternate bridge does not match its published claim")
    return body
