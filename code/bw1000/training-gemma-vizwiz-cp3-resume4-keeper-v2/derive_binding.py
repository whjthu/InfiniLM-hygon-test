"""Derive only the new business request from the exact closed CP4 binding."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat


R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
CP4_FAILED_REQUEST = "efdeb7c6b2714ca08b6d87663b3be548"
CP4_PARENT_BINDING_SHA = "c28ee832d0a424c8e8f061b6545164b370f21d47e60d6755f9256ad5df6fc214"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def wire(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def strict_load(raw):
    def unique(items):
        seen = dict(items)
        need(len(seen) == len(items), "UNIQUE_FROZEN_BINDING_KEYS")
        return seen
    return json.loads(raw, object_pairs_hook=unique)


def derive(raw, request):
    need(sha256(raw).hexdigest() == CP4_PARENT_BINDING_SHA, "EXACT_ORIGINAL_FROZEN_CP4_INPUT_BYTES")
    parent = strict_load(raw)
    need(wire(parent) == raw and parent["request"] == CP4_FAILED_REQUEST
         and parent["schema"] == "vizwiz-native-cp3-resume4-inputs-v1"
         and parent["training_READY"] is False and "parent_binding_SHA256" not in parent
         and len(parent["files"]) == 17 and len(parent["first16_by_rank"]) == 8
         and all(len(row) == 16 for row in parent["first16_by_rank"])
         and len(parent["expected_rank_state"]) == 8 and len(parent["logical_to_physical"]) == 800
         and (parent["nominal_steps"], parent["planned_actual_updates"], parent["skipped_per_rank"], parent["new_per_rank"]) == (25, 1, 12, 4)
         and re.fullmatch("[a-f0-9]{32}", request)
         and request not in {CP4_FAILED_REQUEST, parent["original_request"]}, "EXACT_SUCCESSOR_REQUEST_WITH_UNCHANGED_INPUTS")
    child = dict(parent, request=request, parent_binding_SHA256=CP4_PARENT_BINDING_SHA)
    audited = dict(child)
    audited.pop("parent_binding_SHA256")
    audited["request"] = CP4_FAILED_REQUEST
    need(wire(audited) == raw, "EXACT_RECONSTRUCTED_PARENT_BINDING")
    return wire(child)


def location(request):
    return R / "results" / ("vizwiz-cp3-resume4-inputs-" + request) / "binding.json"


def read_parent(path):
    need(path == path.resolve(strict=True), "EXACT_CANONICAL_ORIGINAL_BINDING")
    identity = lambda item: (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns)
    named = path.lstat()
    need(stat.S_ISREG(named.st_mode) and 0 < named.st_size <= 128 << 10, "EXACT_BOUNDED_ORIGINAL_BINDING")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
        before = os.fstat(stream.fileno())
        raw = stream.read((128 << 10) + 1)
        after = os.fstat(stream.fileno())
    need(identity(named) == identity(before) == identity(after) == identity(path.lstat()) and len(raw) == named.st_size,
         "EXACT_STABLE_PARENT_BINDING")
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--write-once", action="store_true")
    args = parser.parse_args()
    fresh = args.request
    raw = derive(read_parent(location(CP4_FAILED_REQUEST)), fresh)
    out = location(fresh)
    if args.write_once:
        os.umask(0o077)
        out.parent.mkdir(mode=0o700)
        with out.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    print(json.dumps(dict(request=fresh, parent_binding_SHA256=CP4_PARENT_BINDING_SHA,
                          binding_SHA256=sha256(raw).hexdigest(), binding_bytes=len(raw),
                          changed_fields=["parent_binding_SHA256", "request"], files=17,
                          historical_slots=96, next_slots=32, binding_written=args.write_once,
                          actual_optimizer_updates=0, GPU_GO=False), sort_keys=True))


if __name__ == "__main__":
    main()
