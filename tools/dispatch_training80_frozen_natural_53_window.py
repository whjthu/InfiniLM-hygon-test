"""Send one already published natural standby renewal window through the bound transport."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import time
from uuid import uuid4

from stage_sdxl_official_text_encoder import LOCAL, document, save, send, transport


ROOT = Path(__file__).resolve().parents[1]
PLAN = "coordination/tasks/training80-20261129-0022utc-53-frozen-natural-rollover-windows-v1.json"
PLAN_SHA = "7c34e3cdfa361b2f46338aeb70ee6c43584d33549fd093621e44d78226995cf7"
PUBLICATION = "3185d4f753b50fca35ba2deca1915913d65374ca"
GUEST = r"""
from hashlib import sha256
import json
import sys
import traceback

payload = json.load(sys.stdin)
try:
    if sha256(payload["plan"].encode()).hexdigest() != PLAN_SHA:
        raise ValueError("The immutable published schedule changed")
    plan = json.loads(payload["plan"])
    source = payload["source"].encode()
    if sha256(source).hexdigest() != plan["source_SHA256"]:
        raise ValueError("The frozen dispatcher changed")
    scope = {"__name__": "verified_natural_standby_window"}
    exec(compile(source, "<published standby window>", "exec"), scope)
    result = scope["run_window"](plan, payload["window"], PUBLICATION, payload["direct"].encode())
    report = dict(request=REQUEST, rc=0, window=payload["window"], result=result)
except Exception as exc:
    report = dict(request=REQUEST, rc=8, window=payload["window"], error_type=type(exc).__name__,
                  error_SHA256=sha256(str(exc).encode()).hexdigest(),
                  frames=[(f.name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)][-5:])
print(json.dumps(report, sort_keys=True), flush=True)
"""


def read(relative, expected):
    path = (ROOT / relative).resolve(strict=True)
    if not path.is_relative_to(ROOT):
        raise ValueError("Published file is outside this repository")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Published bytes differ")
    return raw


def payload(window):
    plan_text = read(PLAN, PLAN_SHA).decode()
    p = json.loads(plan_text)
    code = read(p["source"], p["source_SHA256"]).decode()
    direct = read(p["direct_source"], p["direct_source_SHA256"]).decode()
    scope = run_path(str(ROOT / p["source"]))
    due = scope["validate"](p)
    if not 0 <= window < len(p["windows"]):
        raise ValueError("Unknown published window")
    if due[p["windows"][window][0]] - time.time() > scope["EARLY_CEILING"]:
        raise ValueError("Window is outside its bounded launch lead time")
    return {"plan": plan_text, "source": code, "direct": direct, "window": window}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", required=True, type=int)
    args = parser.parse_args()
    body = document(payload(args.window))
    request = uuid4().hex
    program = f"REQUEST={request!r}\nPLAN_SHA={PLAN_SHA!r}\nPUBLICATION={PUBLICATION!r}\n" + GUEST
    path = LOCAL / f"training80-next53-window-{args.window:02d}-{request}"
    observation = send(transport(), request=request, program=program, data=body,
                       send_token=path.with_name(path.name + "-send.json"), authority_seconds=22, outcome_seconds=425)
    save(path.with_suffix(".json"), document(observation))
    print(json.dumps({key: observation[key] for key in ("request", "remote_outcome", "response")},
                     sort_keys=True), flush=True)
    return int(observation["remote_outcome"] != "RESPONSE_OBSERVED" or observation["response"]["rc"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
