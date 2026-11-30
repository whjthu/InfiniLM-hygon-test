"""Bind the exact ten-file HY Motion B10 pair to 1103606/f13r1n17."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PARENT, NODE = "1103606", "f13r1n17"
OLD_NODE = "f13r1n14"
OLD_MANIFEST = "965d415fc741f9d1044ff9730e59d3f6570b481cbbae46b5100c097b354329c3"
ORIGINAL_WORKER = HERE.parent / "training-hymotion-b10-first-update-v1/worker.py"
ORIGINAL_WORKER_SHA = "16e62376db64b283e95e8fa5af461486a59bfcc16e17795e24d3d359ca4d74f2"
MEMBERS = {"ASSETS.json", "DEPENDENCIES.json", "guest_guard.py", "held_child.py",
           "owned_processes.py", "owner.py", "pair_contract.py", "paired_worker.py",
           "slurm_accounting.py", "snapshot.py"}
CHANGE = {"owner.py", "guest_guard.py", "paired_worker.py"}


def pin(raw):
    return {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}


def replace(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError("EXACT_N17_DERIVATION_ANCHOR")
    return source.replace(old, new)


def source_bundle(path):
    if path.resolve(strict=True) != path or {item.name for item in path.iterdir()} != MEMBERS | {"SOURCE_FILES.json"}:
        raise ValueError("EXACT_OLD_TEN_FILE_CLOSURE")
    manifest = (path / "SOURCE_FILES.json").read_bytes()
    if pin(manifest)["SHA256"] != OLD_MANIFEST:
        raise ValueError("EXACT_OLD_V1_MANIFEST")
    index = json.loads(manifest)
    result = {}
    if set(index) != MEMBERS:
        raise ValueError("EXACT_OLD_TEN_FILE_CLOSURE")
    for name, stamp in index.items():
        member = path / name
        if member.resolve(strict=True) != member or not member.is_file() or member.is_symlink():
            raise ValueError("EXACT_OLD_MEMBER_PATH")
        raw = member.read_bytes()
        if pin(raw) != stamp:
            raise ValueError("EXACT_OLD_MEMBER_BYTES")
        result[name] = raw
    return result


def render(source, out, parent=PARENT, node=NODE):
    if (parent, node) != (PARENT, NODE):
        raise ValueError("EXACT_1103606_N17_PLACEMENT")
    prior = source_bundle(source.resolve(strict=True))
    owner = prior["owner.py"].decode()
    owner = replace(owner, "admitted n14 DCU", "admitted n17 DCU")
    owner = replace(owner, f'NODE, PARENT, UID = "{OLD_NODE}", "{PARENT}", 154459',
                    f'NODE, PARENT, UID = "{NODE}", "{PARENT}", 154459')
    owner = replace(owner, '"20", NODE, "cpu=4,mem=20G,node=1"',
                    f'"20", "{OLD_NODE}", "cpu=4,mem=20G,node=1"')
    owner = replace(owner, "hymotion-b10-cp1to2-v1-", "hymotion-b10-cp1to2-v2-n17-", count=3)
    owner = replace(owner, 'actual["step"] == step and actual["boot_id"] == shape["boot"]',
                    'actual["step"] == step and actual["node"] == NODE and actual["boot_id"] == shape["boot"]')
    owner = replace(owner, 'guard["step"] == row[0] and guard["visible_device_count"]',
                    'guard["step"] == row[0] and guard["node"] == NODE and guard["visible_device_count"]')
    owner = replace(owner, 'post["terminal_gpu"] == roles["gpu"][0] and post["boot_id"]',
                    'pre["node"] == post["node"] == NODE and post["terminal_gpu"] == roles["gpu"][0] and post["boot_id"]')
    guest = prior["guest_guard.py"].decode()
    guest = replace(guest, "import re\n", "import re\nimport socket\n")
    guest = replace(guest, 'owner.need(owner.STEP.fullmatch(step) and assignment.isdecimal()',
                    'owner.need(socket.gethostname().split(".")[0] == pre["node"] == owner.NODE\n'
                    '               and owner.STEP.fullmatch(step) and assignment.isdecimal()')
    guest = replace(guest, 'dict(request=auth["request"], step=step, assigned_Slurm_ordinal',
                    'dict(request=auth["request"], node=owner.NODE, step=step, assigned_Slurm_ordinal')
    original = ORIGINAL_WORKER.read_bytes()
    if pin(original)["SHA256"] != ORIGINAL_WORKER_SHA:
        raise ValueError("EXACT_PUBLISHED_6219_GUEST_BASE")
    raw = original.decode()
    native = raw[raw.index("def assigned_step():"):raw.index("def recipe(")]
    native = replace(native, f'== "{OLD_NODE}"', f'== "{NODE}"')
    both = prior["paired_worker.py"].decode()
    both = replace(both, "import os\n", "import os\nimport socket\n")
    both = replace(both, "def original_worker():", native + "def original_worker():")
    both = replace(both, "original.assigned_step()", "assigned_step()", count=2)
    members = dict(prior, **{"owner.py": owner.encode(), "guest_guard.py": guest.encode(),
                             "paired_worker.py": both.encode()})
    if {name for name in MEMBERS if members[name] != prior[name]} != CHANGE:
        raise ValueError("EXACT_PLACEMENT_ONLY_CHANGED_RUNTIME_FILES")
    for name, raw in members.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    manifest = (json.dumps({name: pin(raw) for name, raw in members.items()}, indent=2, sort_keys=True) + "\n").encode()
    out.mkdir(mode=0o700)
    for name, raw in {**members, "SOURCE_FILES.json": manifest}.items():
        with (out / name).open("xb") as output:
            output.write(raw)
    return pin(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", default=PARENT)
    parser.add_argument("--node", default=NODE)
    args = parser.parse_args()
    print(json.dumps(render(args.source, args.out, args.parent, args.node), sort_keys=True))
