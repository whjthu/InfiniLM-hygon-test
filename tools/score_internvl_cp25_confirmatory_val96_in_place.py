"""Score the sealed InternVL confirmation set without exporting predictions."""

import argparse
from base64 import b64decode
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import sys


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014/results")
WORK = ROOT / "training-internvl-gqa56-cp25-confirmatory-val96-hip-v1"
STAGE = ROOT / "training-internvl-gqa56-cp25-confirmatory-val96-user-only-chunked-v2/input"
SCOPE = "dc0dde78454341daac491e53b0cb47c3"
MANIFEST = "84aa5e180ccd107f115b88b2a0b52c13e2916d43674176ddd477fe5825e5f292"
OUTCOME = "b0ae005901d6dc2d074b5718db77500a423f336555470eb8b0eb281d8481f2cc"
SEAL = "b8f3b4400f28309fce1248e0cbce8b46e92c6fa0c8751103b3e0477ee034bab1"
INPUT = "b28894645f035dda3ccaeb27e6cfa606c7dfc3bbcbaf657d4c79d0f5f93eba38"
PROMPTS = "8ff40c84f5eaf2995234b834bd2c37353b6a6ec99d155f38af55738a15d9dc8f"
GOLD = "1fbfbbee2635fa8221be9304de382ce0d6cc8a7d737cff9d2ca753b0542748f5"


def digest(raw):
    return sha256(raw).hexdigest()


def exact(path, pin, cap):
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("Expected frozen regular file")
    with path.open("rb") as stream:
        raw = stream.read(cap + 1)
    if not 0 < len(raw) <= cap or digest(raw) != pin:
        raise ValueError("Frozen scoring input differs")
    return raw


def save(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def score(request, gold):
    if not re.fullmatch("[0-9a-f]{32}", request) or request == SCOPE:
        raise ValueError("New scoring request required")
    if not 0 < len(gold) <= 16384 or digest(gold) != GOLD:
        raise ValueError("Exact frozen official GQA labels required")
    bound = json.loads(exact(WORK / "outcome.json", OUTCOME, 65536))
    if (bound["request"], bound["actual_step"], bound["post_step"], bound["gold_read"],
            bound["fresh_clean_post"], bound["sealed_paired_predictions"]["seal_SHA256"]) != (
            SCOPE, "1103606.5382", "1103606.5383", False, True, SEAL):
        raise ValueError("Exact terminal prediction scope required")
    source = WORK / "source"
    manifest = json.loads(exact(source / "SOURCE.json", MANIFEST, 65536))
    module = source / "internvl_gqa_val96.py"
    member = manifest["files"][module.name]
    if manifest["request"] != SCOPE or len(exact(module, member["SHA256"], 65536)) != member["bytes"]:
        raise ValueError("Exact published scoring logic required")
    data = runpy.run_path(str(module))["score"]
    if data.__globals__["PROMPTS_SHA"] != PROMPTS:
        raise ValueError("Frozen prompt reference differs")
    data.__globals__["GOLD_SHA"] = GOLD
    prompts = exact(STAGE / "prompts.json", PROMPTS, 1 << 18)
    target = ROOT / ("training-internvl-gqa56-cp25-confirmatory-val96-score-" + request)
    target.mkdir(mode=0o700)
    save(target / "prompts.json", prompts)
    save(target / "gold.private.json", gold)
    out = target / "scores.private.json"
    result = data(target, WORK / "predictions", SEAL, INPUT, out)
    raw = out.read_bytes()
    return {"rc": 0, "score_request": request, "scope_request": SCOPE, "scores_SHA256": digest(raw),
            "outbound_answer_or_prediction_rows": 0, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    packet = sys.stdin.buffer.read(24577)
    if not 0 < len(packet) <= 24576:
        raise ValueError("Bounded scoring packet required")
    value = json.loads(packet)
    if set(value) != {"publisher_labels_base64"}:
        raise ValueError("Only sealed public labels may enter scoring")
    result = score(args.request, b64decode(value["publisher_labels_base64"], validate=True))
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
