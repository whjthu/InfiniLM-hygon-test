"""Render existing one-shot HOST carriers for the fixed new MiniCPM scope."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import sys


ROOT = next(path for path in Path(__file__).resolve().parents if (path / "code/bw1000").is_dir())
BW = ROOT / "code/bw1000"
EARLIER = BW / "training-minicpm-off-5725-cp3-half-lr-v1"
PACK = BW / "training-minicpm-off-5725-resume25-v1"
REQUEST = "9c0243d5cce74f068b9b6eaa31572267"
STAGE_DIR = "code/bw1000/training-minicpm-off-half-cp3-native-cp4-v1"
GPU_SCHEMA = "training80.minicpm-off-half-cp3-native-cp4-owner.v1"
STAGE_SCHEMA = "minicpm-off-half-cp3-native-cp4-host-stage-claim.v1"
BLOCKED = ("e4f813cd3661443a896f56ff19dbb02c", "5be85fdaad2d4dfba7b6d08f2b0063df",
           "f14005cbf7b24cfc9bc4b131ffb1e0bf", "77cffcb6fdb6445d9dffada6840e587f")


def verify(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("EXACT_MINICPM_CARRIER_PROVIDER_BYTES")
    return raw


def swap(code, before, after):
    if code.count(before) != 1:
        raise ValueError("EXACT_ORIGINAL_CARRIER_OVERLAY_ANCHOR")
    return code.replace(before, after, 1)


def carriers(manifest):
    if not re.fullmatch("[a-f0-9]{64}", manifest):
        raise ValueError("EXACT_FRESH_MANIFEST")
    path = EARLIER / "carriers.py"
    source = verify(path, "10f1feffc8ccdaa837d8c5b42698b2abbff32c18f42c39b90dc806232359a05f").decode()
    source = swap(source, "from render import BLOCKED, HERE, swap, verify", "")
    namespace = dict(__name__="cp4_old_carrier", __file__=str(path), BLOCKED=BLOCKED, HERE=EARLIER,
                     swap=swap, verify=verify)
    exec(compile(source, str(path), "exec"), namespace)
    namespace.update(MANIFEST=manifest, SCHEMA=GPU_SCHEMA)
    return namespace


def stage(manifest, publication):
    ns = carriers(manifest)["stage"](publication)
    ns["HERE"] = ROOT / STAGE_DIR
    template = ns["template"]

    def amended(name, changes):
        text = template(name, changes)
        if name == "prepare.py":
            text = swap(text, "target.MANIFEST, 17)", "target.MANIFEST, 19)")
            text = swap(text, "len(files) == 40, \"EXACT_40_STAGE_SOURCE_MEMBERS\"",
                        "len(files) == 42, \"EXACT_42_STAGE_SOURCE_MEMBERS\"")
        else:
            text = swap(text, '"minicpm-off-5725-cp3-half-lr-host-stage-claim.v1"', repr(STAGE_SCHEMA))
            # The authoritative target stage source additionally checks REQUEST.
        return text

    ns["template"] = amended
    return ns


def gpu(manifest):
    ns = carriers(manifest)["gpu_launcher"]()
    original = ns["render"]

    def render():
        return swap(original(), f"and claim['scope'] not in {BLOCKED!r}", f"and claim['scope'] == {REQUEST!r}")

    ns["render"] = render
    return ns


def readback_source():
    path = PACK / "readback_launcher.py"
    raw = verify(path, "acd7b4b41cf6dff974ad5f422eefb1ec1419a7fe6f7deb91a677abe03a771a31")
    code = raw.decode()
    code = swap(code, 'check(re.fullmatch("[0-9a-f]{32}", scope), "Invalid original resume scope")',
                f'check(scope == {REQUEST!r} and set(claim["inventory_SHA256"]) == {{"4"}}, "EXACT_NATIVE_CP4_CPU_SCOPE")')
    code = swap(code, '"minicpm-resume25-checkpoint-readback-"', '"minicpm-off-cp4-checkpoint-readback-"')
    code = swap(code, '"minicpm-resume25-reload-"', '"minicpm-off-cp4-reload-"')
    code = swap(code, '"--bind", f"{run}:{run}:ro", "--bind", f"{root}:{root}:ro",',
                ' "--bind", f"{run}:{run}:ro", "--bind", f"{root}:{root}:ro",\n'
                '               "--bind", f"{PROJECT}/results/training-minicpm-off-order2-miopen-5be85fdaad2d:'
                '{PROJECT}/results/training-minicpm-off-order2-miopen-5be85fdaad2d:ro",')
    code = swap(code, 'AllocTRES"', 'AllocTRES,Start,End"')
    code = swap(code, '== 7 and row[0] == step', '== 9 and row[0] == step')
    code = swap(code, 'rows[0][2:4] == ["COMPLETED", "0:0"] and rows[0][5] == NODE,',
                'rows[0][2:4] == ["COMPLETED", "0:0"] and rows[0][5] == NODE\n'
                '              and rows[0][7] <= rows[0][8],')
    code = swap(code, '"TZ": "UTC"}', '"TZ": "UTC", "SLURM_TIME_FORMAT": "standard"}')
    compile(code, "<MiniCPM CP4 independent reader HOST>", "exec")
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--source-publication", required=True)
    args, remainder = parser.parse_known_args()
    sys.argv[1:] = remainder
    stage(args.manifest, args.source_publication)["main"]()


if __name__ == "__main__":
    main()
