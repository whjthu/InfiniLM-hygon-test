"""Derive the original CP10 training pair with a private writable HOME."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


ORIGINAL = "f8377267a261d6fe5a5071aac4324f96a6e392395632a3e9e7e8bbf3281f09bc"
DIAGNOSTIC = "f13754eb19b2fc4233e336e8ab069cda7b6d04ded60acabe1c0e5da5d88c83e1"


def pin(raw):
    return {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}


def members(root, manifest_sha):
    raw = (root / "SOURCE_FILES.json").read_bytes()
    if pin(raw)["SHA256"] != manifest_sha:
        raise ValueError("Unexpected source manifest")
    manifest = json.loads(raw)
    files = {name: (root / name).read_bytes() for name in manifest}
    if any(pin(data) != manifest[name] for name, data in files.items()):
        raise ValueError("An original source member was modified")
    return files


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError("Expected one source anchor: " + before)
    return text.replace(before, after, 1)


def section(text, first, last):
    begin = text.index(first)
    return text[begin:text.index(last, begin)]


def host_source(original, diagnostic):
    release = section(diagnostic, "def demand(", "def exact_terminal_gpu(")
    release = replace_once(release,
                           """'1103606.6936', 'vggt-cp10-cursor2-conv-n01-8005b0e83394-gpu', "FAILED", "1:0" """.rstrip(),
                           """'1103606.6940', 'vggt-cp10-cursor2-conv-n01-87f0e578839f-gpu', "COMPLETED", "0:0" """.rstrip())
    release = replace_once(release, "'1103606.6937', 'vggt-cp10-cursor2-conv-n01-8005b0e83394-post'",
                           "'1103606.6941', 'vggt-cp10-cursor2-conv-n01-87f0e578839f-post'")
    release = replace_once(release, "EXACT_6925_FAILED_AND_6926_INDEPENDENT_CLEAN_POST",
                           "EXACT_6940_SYNCHRONIZED_CONV_AND_6941_INDEPENDENT_CLEAN_POST")
    constants = section(diagnostic, "DIAG_NODE =", "def demand(")
    placed = section(diagnostic, "def placed(", "def active_step(")
    placed = replace_once(placed, 'authority["diagnostic_GO"]', 'authority["training_GO"]')
    placed = replace_once(placed, 'and authority["training_GO"] is False',
                          'and authority["diagnostic_GO"] is False and release["boot"] == ORIGINAL_BOOT')
    placed = replace_once(placed, "EXACT_FRESH_N01_DIAGNOSTIC_AUTHORITY", "EXACT_FRESH_N01_TRAINING_AUTHORITY")
    host = replace_once(original, section(original, "def placed(", "def active_step("), constants + release + placed)
    host = replace_once(host, '    holder = release["row"]\n', "")
    host = replace_once(host, section(host, "    def clear(", "    try:\n        with ExitStack()"),
                        section(diagnostic, "    def clear(", "    try:\n        with ExitStack()"))
    host = replace_once(host, "            clear(history_check=True)",
                        '            closed_gpu, closed_post = clear()\n'
                        '            history_report.update(original_diagnostic_reference=[closed_gpu, closed_post])')
    host = replace_once(host, section(host, "def container(", "def group_work("),
                        section(diagnostic, "def container(", "def group_work("))
    host = replace_once(host, '    argv = container(root, ["/step11-source/worker.py",',
                        '    (root / "output/miopen-diagnostic-home").mkdir(mode=0o700)\n'
                        '    argv = container(root, ["/step11-source/worker.py",')
    host = replace_once(host, 'request], extra=data)', 'request], extra=data, diagnostic_home=True)')
    host = replace_once(host, 'and actual["pci"] in actual["roster"], "EXACT_FRESH_ASSIGNED_HIP_AND_HOST_ROSTER"',
                        'and actual["pci"] == ORIGINAL_PCI, "EXACT_SAME_DIAGNOSTIC_AND_TRAINING_CARD"')
    return host


def derive(original, diagnostic, output):
    files = members(original, ORIGINAL)
    source = host_source(files["host.py"].decode(), members(diagnostic, DIAGNOSTIC)["host.py"].decode())
    compile(source, "host.py", "exec")
    files["host.py"] = source.encode()
    manifest = (json.dumps({name: pin(data) for name, data in files.items()}, sort_keys=True) + "\n").encode()
    output.mkdir()
    for name, data in {**files, "SOURCE_FILES.json": manifest}.items():
        path = output / name
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    return pin(manifest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("original", "diagnostic", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    print(json.dumps(derive(args.original, args.diagnostic, args.output)))
