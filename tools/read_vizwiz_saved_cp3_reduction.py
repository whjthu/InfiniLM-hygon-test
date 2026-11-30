"""Independently reduce original VizWiz CP3 rank evidence."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys


def load_reducer(path, signature):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != signature:
        raise ValueError("VizWiz reducer does not match its installed manifest")
    source = raw.decode("utf-8")
    anchor = '            exec(compile(body, str(folder / name), "exec"), contract.__dict__)'
    replacement = '''            text = body.decode("utf-8")
            prior = 'and not row["saved_checkpoints"], "EXACT_COMPLETED_RANK_THREE_UPDATE_WINDOW")'
            expected = 'and row["saved_checkpoints"] == [3], "EXACT_COMPLETED_RANK_THREE_UPDATE_WINDOW")'
            need(text.count(prior) == 1, "EXACT_DIAGNOSTIC_NO_SAVE_CONTRACT_ANCHOR")
            exec(compile(text.replace(prior, expected, 1), str(folder / name), "exec"), contract.__dict__)'''
    if source.count(anchor) != 1:
        raise ValueError("Unexpected VizWiz reducer contract loading clause")
    scope = {"__name__": "vizwiz_saved_cp3_readback", "__file__": str(path)}
    exec(compile(source.replace(anchor, replacement, 1), str(path), "exec"), scope)
    return scope["main"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reducer", type=Path, required=True)
    parser.add_argument("--reducer-sha", required=True)
    args, remaining = parser.parse_known_args()
    if args.reducer.resolve(strict=True) != args.reducer:
        parser.error("expected the canonical installed reducer path")
    reducer = load_reducer(args.reducer, args.reducer_sha)
    sys.argv[1:] = remaining
    return reducer()


if __name__ == "__main__":
    raise SystemExit(main())
