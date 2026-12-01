"""Assemble a new one-convolution HOST owner from the exact .6379 runtime."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
GUEST = HERE.parent / "training-vggt-cp10-cursor2-single-conv-guest-v1"
ORIGINAL_MANIFEST = "f8377267a261d6fe5a5071aac4324f96a6e392395632a3e9e7e8bbf3281f09bc"
ORIGINAL_HOST = "090d8f8559e0d92d747661512e097baf8633234eacc65939e0ab31cf56b64c78"

GUEST_FILES = {
    "guest.py": "c2358f005dc571d7533c247fbb26858c240402970ddec10945e71fa162e6c3c8",
    "provider.py": "0c72a83f4f2f394ad446532581365aa2147dc5f095b4c898d635f0484cd4419f",
}


def pin(raw):
    return {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}


def pinned(path, digest):
    raw = path.read_bytes()
    if pin(raw)["SHA256"] != digest:
        raise ValueError("source bytes differ: " + path.name)
    return raw


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError("original edit anchor is missing or ambiguous: " + before[:50])
    return text.replace(before, after)


def replace_function(text, name, replacement):
    function, = [item for item in ast.parse(text).body if isinstance(item, ast.FunctionDef) and item.name == name]
    lines = text.splitlines(keepends=True)
    return "".join(lines[:function.lineno-1]) + replacement.strip() + "\n" + "".join(lines[function.end_lineno:])


def adapt(host, policy):
    text = host.decode().replace("\r\n", "\n")
    text = replace(text, 'STEP = re.compile(r"1103606\\.[0-9]+")', policy.decode().strip()
                   + '\n\nSTEP = re.compile(r"1103606\\.[0-9]+")')
    text = replace(text, 'MEMBERS = {"host.py", "probe.py", *("src/" + name for name in (',
                   'MEMBERS = {"host.py", "probe.py", "diagnostic/guest.py", "diagnostic/provider.py",'
                   ' *("src/" + name for name in (')
    text = replace(text, 'return "vggt-cp10-step11-n01-" + request[:12]', 'return DIAG_LABEL + "-" + request[:12]')
    text = replace(text, 'and request not in {"534f7252409b485b96b2eac727ef0382",',
                   'and request not in {"4883bbfb172f47688fd9f7bdf1f15897", "534f7252409b485b96b2eac727ef0382",')
    text = replace(text, '"EXACT_17_SOURCE_MEMBERS"', '"EXACT_DIAGNOSTIC_RUNTIME_MEMBERS"')
    text = replace(text, 'training_GO=False, planned_updates=2, ancestor_assets=checked)',
                   'training_GO=False, planned_updates=0, planned_convolutions=1, ancestor_assets=checked)')
    text = replace_function(text, "placed", '''def placed(authority, release, request, now):
    check_release_document(release, request, boot_format, HEX)
    need(authority["request"] == request and authority["parent"] == PARENT and authority["node"] == NODE
         and authority["root_GO"] is authority["diagnostic_GO"] is authority["ordinary_exclusion_until_post"] is True
         and authority["training_GO"] is False
         and type(authority["port"]) is int and 20000 <= authority["port"] <= 60999
         and 0 <= now - authority["issued_epoch"] <= 60
         and 300 < authority["valid_through_epoch"] - now <= 1800, "EXACT_FRESH_N01_DIAGNOSTIC_AUTHORITY")
''')
    text = replace(text, '(old.UPSTREAM, "/vggt-source", "ro"), (root / "gate", "/gate", "ro"), (root / "output", "/output", "rw"))',
                   '(old.UPSTREAM, "/vggt-source", "ro"), (root / "gate", "/gate", "ro"), (root / "output", "/output", "rw"),\n'
                   '            (root / "diagnostic", "/vggt-conv-diagnostic", "ro"))')
    text = replace(text, '["/step11-source/worker.py", "--arm", "pair", "--request", request,',
                   '["/vggt-conv-diagnostic/guest.py", "run", "--request", request,')
    text = replace(text, 'def clear(history_check=False):\n', 'def clear():\n')
    text = replace(text, '''        listing = rows(q)
        if history_check:
            need(selection(rows(q, holder[0]), 0, holder[0]) == holder, "EXACT_FRESH_6342_TERMINAL")
        for row in listing:
            if STEP.fullmatch(row[0]) and row[5] == NODE and int(row[0].split(".")[-1]) > 6342:
                need(row[2] in TERMINAL and not any(key.startswith("gres/") for key in row[6].split(",")),
                     "N01_NEW_UNATTESTED_START_OR_ACCOUNTING_CONFLICT")
''', '''        def contains_node(spec):
            if spec in {"", "None assigned", "(null)", "None"}:
                return False
            if re.fullmatch(r"f[0-9]{2}r[0-9]+n[0-9]{2}", spec):
                return spec == NODE
            need(re.fullmatch(r"f[0-9rnf,\\[\\]-]+", spec), "UNPARSED_N01_ACCOUNTING_NODELIST")
            expanded = q("scontrol", "show", "hostnames", spec)
            need(expanded and len(expanded) <= 640 and len(expanded) == len(set(expanded)), "EXACT_ACCOUNTING_NODELIST")
            return NODE in expanded
        return check_current_release(rows(q), release, contains_node)
''')
    text = replace(text, '    holder = release["row"]\n', '')
    text = replace(text, '            clear(history_check=True)\n',
                   '            closed_gpu, closed_post = clear()\n'
                   '            history_report.update(original_diagnostic_reference=[closed_gpu, closed_post])\n')
    text = replace(text, '''            need(gpu and gpu[2] in TERMINAL and gpu[5] == NODE and old.resources(gpu, "gpu"), "UNKNOWN_GPU_NO_REPLAY")
''', '''            need(exact_terminal_gpu(gpu, label(args.request, "gpu"), old.resources), "UNKNOWN_GPU_NO_REPLAY")
            # Preserve a real terminal row if the client failed before recording it.
            terminal = stages.setdefault("gpu", {})
            need(terminal.get("row", gpu[:7]) in (None, gpu[:7]), "GPU_CLIENT_AND_INDEPENDENT_ACCOUNTING_DIVERGE")
            terminal["row"] = gpu[:7]
''')
    text = replace(text, '''    path = result_root(args.request) / "pair-result.json"
    verdict = dict(request=args.request, stages=stages, failure=failure, GPU_attempted=attempted, planned_updates=2,
                   pair_result_SHA256=sha256(read(path)).hexdigest() if path.is_file() else None, no_replay=True)''',
                   '''    path = result_root(args.request) / "conv-result.json"
    intent_path = result_root(args.request) / "conv-intent.json"
    verdict = dict(request=args.request, stages=stages, failure=failure, GPU_attempted=attempted, planned_updates=0,
                   planned_convolutions=1, no_replay=True,
                   conv_result_SHA256=receipt_pin(path), conv_intent_SHA256=receipt_pin(intent_path))''')
    text = replace(text, 'and original["planned_updates"] == 2,', 'and original["planned_updates"] == 0,')
    text = replace(text, '''    report = dict(request=args.request, accounted=accounted, exact_clean_post=False, planned_updates=2,
                  actual_updates=None, no_replay=True)''', '''    state = ("GPU_UNKNOWN" if original["GPU_attempted"] and "gpu" not in accounted
             else "POST_UNVERIFIED" if original["GPU_attempted"] else "NOT_DISPATCHED")
    report = dict(request=args.request, accounted=accounted, exact_clean_post=False, planned_updates=0,
                  planned_convolutions=1, status=state, no_replay=True)''')
    start = text.index('    pin = original["pair_result_SHA256"]')
    stop = text.index('    return report', start)
    text = text[:start] + '''    report["status"] = "NO_GUEST_TERMINAL_RESULT"
    pin = original["conv_result_SHA256"]
    intent_pin = original["conv_intent_SHA256"]
    if pin is not None:
        try:
            device = doc(root / "device.json")
            value = json.loads(read(result_root(args.request) / "conv-result.json", pin, ceiling=512 << 10))
            need(device["request"] == args.request and device["step"] == gpu[0] and device["pci"] in scope["roster"],
                 "EXACT_NATIVE_DEVICE_IDENTITY")
            status = guest_status(value, args.request, gpu[0], device["pci"])
            need((status == "SYNCHRONIZED") == (gpu[2:4] == ["COMPLETED", "0:0"]),
                 "GUEST_RESULT_AND_SCHEDULER_DISAGREE")
            need(value["conv_intent_exists"] is bool(intent_pin), "GUEST_INTENT_PIN_MISSING")
            if intent_pin:
                conv = json.loads(read(result_root(args.request) / "conv-intent.json", intent_pin, ceiling=512 << 10))
                need(conv["request"] == args.request and conv["step"] == gpu[0]
                     and conv["assigned_PCI"] == device["pci"] and conv["boot_id"] == scope["boot"]
                     and conv["batch_cursor"] == 2 and conv["global_optimizer_step"] == 11
                     and conv["planned_convolutions"] == 1 and conv["planned_optimizer_updates"] == 0,
                     "EXACT_CURSOR2_CONV_INTENT")
            report.update(status=status, conv_result_SHA256=pin, conv_intent_SHA256=intent_pin,
                          actual_assigned_PCI=device["pci"], original_n01_PCI=ORIGINAL_PCI,
                          same_n01_PCI_as_6379=device["pci"] == ORIGINAL_PCI,
                          same_boot_as_6379=scope["boot"] == ORIGINAL_BOOT)
        except (OSError, ValueError, KeyError, TypeError) as error:
            report.update(status="GUEST_RESULT_UNVERIFIED", guest_error=type(error).__name__)
''' + text[stop:]
    text = replace_function(text, "reader_command", '''
def receipt_pin(path):
    try:
        return sha256(read(path, ceiling=512 << 10)).hexdigest()
    except (OSError, ValueError):
        # Keep the scheduler outcome when an optional guest receipt cannot be read.
        return None


def observe(old, request):
    gpu, post, later = closure_rows(rows(q), lambda spec: spec == NODE or (
        "[" in spec and NODE in q("scontrol", "show", "hostnames", spec)))
    return dict(request=request, node=NODE, parent=PARENT, original_GPU=gpu, original_post=post,
                later_numbered_GPU_rows=later, grants_resource=False)
''')
    text = replace(text, '"stage", "start", "readback", "cpu-command", "compute-pre"',
                   '"stage", "start", "readback", "observe", "compute-pre"')
    text = replace(text, 'if mode in {"readback", "cpu-command"}:', 'if mode == "readback":')
    text = replace(text, '''        if mode == "cpu-command":
            command.add_argument("--cpu-request", required=True)
''', '')
    text = replace(text, '''            if args.mode == "cpu-command":
                out = reader_command(root, out, args)''', '')
    text = replace(text, '''        else:
            out = independent(root, old, args)''',
                   '''        elif args.mode == "observe":
            out = observe(old, args.request)
        else:
            out = independent(root, old, args)''')
    compile(text, "<VGGT single-convolution HOST>", "exec")
    return text.encode()


def render(source, output):
    original = json.loads(pinned(source / "SOURCE_FILES.json", ORIGINAL_MANIFEST))
    files = {name: pinned(source / name, info["SHA256"]) for name, info in original.items()}
    if len(files) != 17 or any(pin(raw) != original[name] for name, raw in files.items()):
        raise ValueError("the exact .6379 17-file runtime is required")
    if pin(files["host.py"])["SHA256"] != ORIGINAL_HOST:
        raise ValueError("the .6379 HOST entry differs")
    files["host.py"] = adapt(files["host.py"], (HERE / "policy.py").read_bytes())
    files.update({"diagnostic/" + name: pinned(GUEST / name, digest) for name, digest in GUEST_FILES.items()})
    manifest = (json.dumps({name: pin(raw) for name, raw in files.items()}, sort_keys=True) + "\n").encode()
    output.mkdir(mode=0o700)
    for name, data in {**files, "SOURCE_FILES.json": manifest}.items():
        path = output / name
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    return pin(manifest)["SHA256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(render(args.source, args.out))
