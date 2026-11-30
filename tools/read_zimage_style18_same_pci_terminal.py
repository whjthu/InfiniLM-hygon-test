"""Read an original Style18 terminal with the installed accounting-line boundary."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


OLD = "    rows=[row.split('|') for row in actual if row]"
NEW = "    rows=[row.split('|') for row in actual.splitlines() if row]"


def reader(stage, source_sha):
    manifest = (stage / "SOURCE_FILES.json").read_bytes()
    if sha256(manifest).hexdigest() != source_sha:
        raise ValueError("Installed Style18 manifest differs")
    description = json.loads(manifest)
    if description["same_pci_protection"] != "v2" or description["label"] != stage.name:
        raise ValueError("Unexpected Style18 arm")
    source = stage / "device_entry.py"
    raw = source.read_bytes()
    member = description["files"]["device_entry.py"]
    if member != {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}:
        raise ValueError("Installed Style18 device code differs")
    text = raw.decode("utf-8")
    if text.count(OLD) != 1:
        raise ValueError("Unexpected Style18 reader accounting expression")
    scope = {"__name__": "style18_terminal_readback", "__file__": str(source)}
    exec(compile(text.replace(OLD, NEW, 1), str(source), "exec"), scope)
    scope["manifest"](stage, source_sha)
    return scope["independent_terminal"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--post-sha", required=True)
    args = parser.parse_args()
    if args.stage.resolve(strict=True) != args.stage or not all(
        re.fullmatch("[a-f0-9]{64}", value) for value in (args.source_sha, args.post_sha)
    ):
        parser.error("expected a canonical stage and exact SHA-256 pins")
    print(json.dumps(reader(args.stage, args.source_sha)(args), sort_keys=True))


if __name__ == "__main__":
    main()
