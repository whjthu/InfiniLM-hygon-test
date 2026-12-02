"""Run one local training entry point when its producer publishes a complete manifest."""

from argparse import ArgumentParser, REMAINDER
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import monotonic, sleep


def wait_for_input(manifest, timeout, interval=3):
    deadline = monotonic() + timeout
    while True:
        if manifest.is_file() and manifest.stat().st_size:
            return True
        remaining = deadline - monotonic()
        if remaining <= 0:
            return False
        sleep(min(remaining, interval))


def event(state, manifest):
    print(json.dumps({"state": state, "input": str(manifest),
                      "at": datetime.now(timezone.utc).isoformat()}), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("command", nargs=REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not args.manifest.is_absolute() or not 1 <= args.timeout <= 3600 or not command or not Path(command[0]).is_absolute():
        parser.error("Expected an absolute manifest and command with a bounded wait")
    event("WAITING_FOR_DATA", args.manifest)
    if not wait_for_input(args.manifest, args.timeout):
        event("DATA_WAIT_TIMED_OUT", args.manifest)
        return 2
    event("DATA_MANIFEST_PRESENT", args.manifest)
    os.execv(command[0], command)


if __name__ == "__main__":
    raise SystemExit(main())
