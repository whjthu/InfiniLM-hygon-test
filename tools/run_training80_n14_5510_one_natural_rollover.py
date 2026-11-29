"""Submit a single successor to the proved terminal f13r1n14 standby worker."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from uuid import uuid4

from stage_sdxl_official_text_encoder import LOCAL, document, save, send, transport


ROOT = Path(__file__).resolve().parents[1]
CLAIM = ROOT / "coordination/tasks/training80-n14-5510-one-exact-natural-rollover.json"
SOURCE = ROOT / "code/bw1000/fleet-dcu-standby-two-protected-rollovers-v1.py"
SOURCE_SHA = "aba5c688fd2065787aaeb46ab67df3794977431be83a01eaabcc0b37cb54bc7e"
PROGRAM = """from hashlib import sha256
import json
import os
import sys
import traceback

packet = json.load(sys.stdin)
try:
    if sha256(packet["claim"].encode()).hexdigest() != CLAIM_SHA:
        raise ValueError("Published claim differs")
    claim = json.loads(packet["claim"])
    source = packet["source"].encode()
    if sha256(source).hexdigest() != SOURCE_SHA or claim["source_SHA256"] != SOURCE_SHA:
        raise ValueError("Published guarded renewal differs")
    os.umask(0o077)
    os.environ.update(TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="standard")
    module = {"__name__":"published_one_node_standby"}
    exec(compile(source, "<published standby guard>", "exec"), module)
    module["read"](module["PROBE"], 65536, module["PINS"][module["PROBE"]])
    result = module["renew"](claim["policy"], PUBLICATION)
    value = dict(request=REQUEST, rc=0, result=result)
except Exception as error:
    value = dict(request=REQUEST, rc=9, error_type=type(error).__name__,
                 error_SHA256=sha256(str(error).encode()).hexdigest(),
                 frames=[(f.name, f.lineno) for f in traceback.extract_tb(error.__traceback__)][-5:])
print(json.dumps(value, sort_keys=True), flush=True)
"""


def payload(claim_sha, publication):
    src, raw = SOURCE.read_bytes(), CLAIM.read_bytes()
    if sha256(src).hexdigest() != SOURCE_SHA or sha256(raw).hexdigest() != claim_sha:
        raise ValueError("Local pinned bytes differ")
    claim = json.loads(raw)
    policy = claim["policy"]
    old = policy["predecessor"]
    if (claim["schema"], old["node"], old["parent"], old["step"], policy["allow_live_controls"], policy["protected"]) != (
            "bw1000.training80.n14_exact_natural_rollover.v1", "f13r1n14", "1103606", "1103606.5510", False, {}):
        raise ValueError("Published predecessor or permission differs")
    if not re.fullmatch(r"[a-f0-9]{40}", publication) or not re.fullmatch(r"[a-f0-9]{32}", policy["request"]):
        raise ValueError("Publication or successor identity differs")
    return policy["request"], document({"source":src.decode(), "claim":raw.decode()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim-sha", required=True)
    parser.add_argument("--publication", required=True)
    args = parser.parse_args()
    request, body = payload(args.claim_sha, args.publication)
    program = (f"REQUEST={request!r}\nCLAIM_SHA={args.claim_sha!r}\nSOURCE_SHA={SOURCE_SHA!r}\n"
               f"PUBLICATION={args.publication!r}\n" + PROGRAM)
    path = LOCAL / f"training80-n14-5510-original-successor-{request}"
    observation = send(transport(), request=request, program=program, data=body,
                       send_token=path.with_name(path.name + "-send.json"), authority_seconds=22, outcome_seconds=140)
    save(path.with_suffix(".json"), document(observation))
    print(json.dumps({k: observation[k] for k in ("request", "remote_outcome", "response")}, sort_keys=True), flush=True)
    return int(observation["remote_outcome"] != "RESPONSE_OBSERVED" or observation["response"]["rc"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
