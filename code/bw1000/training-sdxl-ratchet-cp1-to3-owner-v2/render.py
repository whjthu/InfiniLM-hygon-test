"""Render an immutable one-device owner around the exact ratchet continuation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
BW = HERE.parent
OLD_HOST = "686c7cc61b2b8b3862ad47a58376700cf5d2f946ba7c8fca392023335eae16ab"
SCIENCE = "4eb734ca272ceeb7c4ade710d7bd5494473a05cd62f5882cc0de826bd6ba6cbf"
MEMBERS = {"device.py", "run.py", "ratchet_input.py", "sdxl_cc0_witness.py",
           "transforms.py", "original_delta.py", "resume_contract.py", "ORIGINAL-5777.json"}


def pinned(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("SOURCE_SHA")
    return raw


def replace(code, before, after):
    if code.count(before) != 1:
        raise ValueError("EXACT_RENDER_ANCHOR: " + before)
    return code.replace(before, after)


def splice(code, first, last, replacement=""):
    return replace(code, code[code.index("def " + first):code.index("def " + last)], replacement)


def render(science, out, parent, node):
    if (parent not in {"1103606", "1194900"} or not re.fullmatch(r"f\d{2}r\d+n\d{2}", node)
            or node == "f12r3n03"):
        raise ValueError("PERMITTED_EXPLICIT_PARENT_NODE")
    pins = json.loads(pinned(science / "SOURCE_FILES.json", SCIENCE))
    if set(pins) != MEMBERS or {x.name for x in science.iterdir()} != MEMBERS | {"SOURCE_FILES.json"}:
        raise ValueError("EXACT_EIGHT_SCIENCE_MEMBERS")
    members = {name: pinned(science / name, pin["SHA256"]) for name, pin in pins.items()}
    if any(len(raw) != pins[name]["bytes"] for name, raw in members.items()):
        raise ValueError("SCIENCE_EXTENT")
    device = members["device.py"].decode()
    device = replace(device, 'job == "1194900"', f'job == owner["parent"] == "{parent}"')
    device = replace(device, '== "f12r3n03"', f'== owner["node"] == "{node}"')
    members["device.py"] = device.encode()
    host = pinned(BW / "training-sdxl-cc0-native-first-update-owner-v3/host.py", OLD_HOST).decode()
    host = replace(host, "One guarded n03 SDXL update with separate zero-GRES pre/post and sealed readback.",
                         "One guarded SDXL ratchet CP1 to CP3 run with independent zero-GRES readback.")
    host = replace(host, 'PARENT, NODE, UID = "1194900", "f13r4n03", 154459',
                         f'PARENT, NODE, UID = "{parent}", "{node}", 154459')
    host = replace(host, 'return "sdxl-cc0-first1-v3-" + request[:12]',
                         'need(request[:12] not in {"a0b179fcd546", "1bef2b14ca9e"}, "NO_HISTORICAL_REQUEST")\n'
                         '    return "sdxl-ratchet-cp1to3-v2-" + request[:12]')
    host = replace(host, 'b"/owner-code/device.py" in argv', 'b"/scope/device.py" in argv')
    for first, last in (("assets(", "scope("), ("guest(", "compute("), ("checkpoint_hash(", "start(")):
        host = splice(host, first, last)
    incumbent = (HERE / "host.inc.py").read_text(encoding="utf-8")
    host = replace(host, "def scope(auth, request):", incumbent + "\n\ndef scope(auth, request):")
    host = replace(host, '    if role != "gpu":\n        return 0',
                         '    if role == "pre":\n        return preflight(target, work, args.request, step, base)\n'
                         '    if role == "post":\n        return 0')
    host = replace(host, 'doc = dict(request=args.request, step=step, boot=auth["boot"], pci=auth["pci"])',
                         'doc = dict(request=args.request, step=step, boot=auth["boot"], pci=auth["pci"], node=NODE, parent=PARENT)')
    host = replace(host, '            _, pin = base.proof(work, args.request, "pre", pre)',
                         '            _, pin = base.proof(work, args.request, "pre", pre)\n'
                         '            pre_runtime(base, work, args.request, pre[0])')
    host = replace(host, 'planned_updates=1, actual_optimizer_updates=None',
                         'planned_updates=2, actual_optimizer_updates=None')
    post = host[host.index('        with old.held_lock():\n            scheduler_guard(target, old)\n            need(base.role_row(old, args.request, "post")'):
                host.index('        phase = "terminal_readback"')]
    host = replace(host, post, '        independent_post(args, target, work, base, old, account, intent, gpu)\n')
    old_except = '    except BaseException as error:\n        outcome = dict(request=args.request, planned_updates=2, actual_optimizer_updates=None,'
    new_except = ('    except BaseException as error:\n'
                  '        followup = None\n'
                  '        if attempted and not (work / "post-intent.json").exists() and phase != "independent_zero_gres_post":\n'
                  '            try:\n'
                  '                gpu = base.role_row(old, args.request, "gpu", terminal=True)\n'
                  '                if gpu is not None and (seen is None or gpu[0] == seen):\n'
                  '                    independent_post(args, target, work, base, old, account, intent, gpu)\n'
                  '                    followup = observe(args.request, work, base, old)\n'
                  '            except Exception as post_error:\n'
                  '                followup = {"post_error_type": type(post_error).__name__,\n'
                  '                            "post_error_SHA256": sha256(str(post_error).encode()).hexdigest()}\n'
                  '        outcome = dict(request=args.request, planned_updates=2, actual_optimizer_updates=None, followup=followup,')
    host = replace(host, old_except, new_except)
    host = replace(host, '"terminal", "compute-pre"', '"terminal", "cpu-read", "compute-pre"')
    host = replace(host, 'for key in ("common", "support", "pilot", "legacy", "runtime-import-proof", "tracker-proof",\n'
                         '                        "runtime-terminal-proof"):',
                         'for key in ("common", "support"):')
    host = replace(host, '        elif name != "terminal":',
                         '        elif name == "cpu-read":\n'
                         '            command.add_argument("--terminal-sha", required=True)\n'
                         '        elif name != "terminal":')
    host = replace(host, '    if args.mode == "terminal":\n        staged(base, target, args.request)\n'
                         '        print(json.dumps(observe(args.request, work, base, old), sort_keys=True))\n        return 0',
                         '    if args.mode == "terminal":\n        staged(base, target, args.request)\n'
                         '        print(json.dumps(observe(args.request, work, base, old), sort_keys=True))\n        return 0\n'
                         '    if args.mode == "cpu-read":\n'
                         '        return cpu_read(args, target, work, base, old)')
    # Freeze the manifest members without making host.py depend on its own hash.
    members["host.py"] = host.encode()
    members["reader.py"] = (HERE / "reader.py").read_bytes()
    for name, raw in members.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    out.mkdir(mode=0o700)
    for name, raw in members.items():
        with (out / name).open("xb") as stream:
            stream.write(raw)
    manifest = (json.dumps({name: {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}
                            for name, raw in members.items()}, sort_keys=True) + "\n").encode()
    with (out / "SOURCE_FILES.json").open("xb") as stream:
        stream.write(manifest)
    return sha256(manifest).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--science", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parent", required=True)
    ap.add_argument("--node", required=True)
    args = ap.parse_args()
    print(render(args.science, args.out, args.parent, args.node))
