"""Reopen the original SDXL pair using its observed dataloader step counters."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys


ACCELERATOR = Path("/usr/local/lib/python3.10/dist-packages/accelerate/accelerator.py")
ACCELERATOR_SHA = "47088e0ab3bf21eec97e16afa14595e1db511f6ead9ab85c4eaa5f6f66fe5e61"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def body():
    raw = ACCELERATOR.read_bytes()
    require(sha256(raw).hexdigest() == ACCELERATOR_SHA, "EXACT_ACTUAL_ACCELERATE_SOURCE")
    tree = ast.parse(raw)
    methods = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_do_sync"]
    require(len(methods) == 1, "ONE_ACCELERATE_ACCUMULATION_FUNCTION")
    expected = ast.parse("self.gradient_state.sync_with_dataloader and self.gradient_state.end_of_dataloader", mode="eval")
    clear = ast.parse("self.step = 0").body[0]
    resets = [node for node in ast.walk(methods[0]) if isinstance(node, ast.If)
              and ast.dump(node.test) == ast.dump(expected.body)
              and any(ast.dump(line) == ast.dump(clear) for line in node.body)]
    require(len(resets) == 1, "VERIFIED_END_OF_DATALOADER_ACCUMULATION_RESET")


def run(reader, reader_sha, request, step, result_sha):
    body()
    raw = reader.read_bytes()
    require(sha256(raw).hexdigest() == reader_sha, "EXACT_ORIGINAL_ZERO_GRES_READER")
    scope = {"__name__": "sdxl_original_cp3_reader", "__file__": str(reader)}
    anchor = 'type(rng["step"]) is int and rng["step"] > 0'
    source = raw.decode()
    require(source.count(anchor) == 1, "EXACT_ORIGINAL_RNG_ASSERTION")
    replacement = 'type(rng["step"]) is int and rng["step"] == {2: 2, 3: 0}[step]'
    exec(compile(source.replace(anchor, replacement, 1), str(reader), "exec"), scope)
    sys.path.insert(0, str(reader.parent))
    result = scope["main"]("cpu-state", request, step, result_sha)
    result["verified_accumulate_reset_at_end_of_dataloader"] = True
    result["original_reader_SHA256"] = reader_sha
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, required=True)
    for field in ("reader-sha", "request", "step", "result-sha"):
        parser.add_argument("--" + field, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.reader, args.reader_sha, args.request, args.step, args.result_sha), sort_keys=True))
