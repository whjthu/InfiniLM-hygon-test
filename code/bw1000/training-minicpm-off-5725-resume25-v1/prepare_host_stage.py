"""Prepare the source-only cluster stage for the published MiniCPM resume package."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import ModuleType


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ORIGINAL = REPO / "local-only/minicpm-off-order2-miopen-host-stage-carrier-v1"
SOURCE = "585b305664f076f5d5e1880a126a187266cf4a4f"
MANIFEST = "4188fda5b057fb4a69a9aa74ebbb88db1cf14a2f21fd2ee1d57af37403900580"
TEMPLATES = {
    "target.py": "4063f9c45ea9f293b3b0210cb339cbed3f3011976ea36d5967207a903ea41f8b",
    "prepare.py": "1e8f7922542d6569a309876df90cffe837c6c904db28ca1b8fb1f0c2b00c99a4",
}


def template(name, changes):
    raw = (ORIGINAL / name).read_bytes()
    if sha256(raw).hexdigest() != TEMPLATES[name]:
        raise ValueError(f"Original MiniCPM carrier changed: {name}")
    source = raw.decode()
    for original, replacement in changes:
        if source.count(original) != 1:
            raise ValueError(f"Expected one carrier anchor: {original}")
        source = source.replace(original, replacement, 1)
    return source


def target_source():
    return template("target.py", (
        ('STAGE_DIR = "code/bw1000/training-minicpm-off-native-ordered-adamw-private-miopen-v4"',
         f'STAGE_DIR = "{HERE.relative_to(REPO).as_posix()}"'),
        ('SOURCE = "8c99b2c8a68b236d0af9a6698f50fa91c01fcad6"', f'SOURCE = "{SOURCE}"'),
        ('MANIFEST = "bb47e74a85630f1d80946c3e698cf1c509a549b9e267e5442d6a999c976c9257"',
         f'MANIFEST = "{MANIFEST}"'),
        ('SCHEMA = "minicpm-off-order2-miopen-host-stage-claim.v1"',
         'SCHEMA = "minicpm-off-5725-resume25-host-stage-claim.v1"'),
        ('"1fde0c1744ce40898ed9d7a2724f0fac", "60e42ea424e64f73b7f6c14cccffbc54"}',
         '"1fde0c1744ce40898ed9d7a2724f0fac", "60e42ea424e64f73b7f6c14cccffbc54", '
         '"e4f813cd3661443a896f56ff19dbb02c"}'),
        ('== (64, 2, 0)', '== (736, 23, 0)'),
    ))


def load_target():
    target = ModuleType("target")
    source = target_source()
    exec(compile(source, "resume HOST carrier", "exec"), target.__dict__)
    return target, source


def load_prepare(target, target_code):
    prepare = template("prepare.py", (
        ("add_manifest(files, rendered, target.STAGE_DIR, target.MANIFEST, 13)",
         "add_manifest(files, rendered, target.STAGE_DIR, target.MANIFEST, 17)"),
        ('len(files) == 36, "EXACT_36_STAGE_SOURCE_MEMBERS"', 'len(files) == 40, "EXACT_40_STAGE_SOURCE_MEMBERS"'),
        ('(HERE / "target.py").read_text(encoding="utf-8")', 'TARGET_CODE'),
    ))
    if "target" in sys.modules:
        raise ValueError("Carrier requires its own target module")
    sys.modules["target"] = target
    try:
        bindings = {"__name__": "resume_host_prepare", "__file__": str(ORIGINAL / "prepare.py"),
                    "TARGET_CODE": target_code}
        exec(compile(prepare, "resume HOST packet builder", "exec"), bindings)
    finally:
        del sys.modules["target"]
    return bindings


def check_holds(target):
    for name in ("user-slurm-node-holds.json", "infiniops-slurm-node-hold.json"):
        record = json.loads((REPO / "coordination/training" / name).read_bytes())
        if target.NODE in record["nodes"]:
            raise ValueError("The intended resume node is in a handover roster")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--claim", type=Path, required=True)
    parser.add_argument("--transport-request", required=True)
    mode = parser.add_subparsers(dest="mode", required=True)
    claim = mode.add_parser("claim")
    claim.add_argument("--run-request", required=True)
    claim.add_argument("--port", type=int, required=True)
    pack = mode.add_parser("pack")
    pack.add_argument("--claim-publication", required=True)
    pack.add_argument("--claim-sha", required=True)
    pack.add_argument("--rendered", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target, code = load_target()
    check_holds(target)
    if args.mode == "claim":
        scope = target.scope_doc(args.run_request, args.port)
        claim_body = target.wire(target.claim_doc(scope, args.transport_request))
        target.put(args.scope, target.wire(scope))
        target.put(args.claim, claim_body)
        print(target.digest(claim_body))
        return
    prepare = load_prepare(target, code)
    products = prepare["pack"](target.stable(args.scope.resolve(), 4096), target.stable(args.claim.resolve(), 8192),
                               args.claim_sha, args.transport_request, args.claim_publication, args.rendered)
    args.output.mkdir(mode=0o700)
    for name, raw in products.items():
        target.put(args.output / name, raw)
    print(products["PACK.json"].decode(), end="")


if __name__ == "__main__":
    main()
