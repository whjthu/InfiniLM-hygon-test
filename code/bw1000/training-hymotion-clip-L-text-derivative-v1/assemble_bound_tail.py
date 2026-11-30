"""Assemble the acknowledged official tail after rehashing the retained prefix on this host."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from uuid import UUID, uuid5

import stage_bound_tail as original


SENDER_SHA = "d17837ec5981486856305a7233e3708c5f01a269b3e80738dbdb354d88a18515"
PLAN_SHA = "c7b968513fb054ab4e91b65d6546830b9beba5d7026d38b6f4938b8ef9cbdc10"
INTENT_SHA = "380860b8932eecccd5b546dd54d0b0166e4de52fbacdf992edd7d2e59174ca68"
FIRST_ASSEMBLY = "9eea27c274d95931a254f16ce9ad2105"
ANCHOR = 'save(root/"assembly-intent.json", json.dumps(dict(request=REQUEST,original=CLAIM["request"])).encode())'
RECHECK = '''import time
intent=(root/"assembly-intent.json").read_bytes()
need(digest(intent)==INTENT_SHA and json.loads(intent)==dict(request=FIRST_ASSEMBLY,original=CLAIM["request"]),
     "EXACT_PRIOR_ASSEMBLY_INTENT")
_, origin=receiver.origin(CLAIM)
fresh=receiver.prefix_read(CLAIM,origin,time.monotonic()+50)
metadata={name:receiver.sig(receiver.read_small(origin/name,pin)) for name,pin in CLAIM["metadata"].items()}
need(metadata==CLAIM["metadata"] and fresh["verified_prefix_intervals"]==CLAIM["source_ranges"][:2],
     "FRESH_SAME_HOST_OFFICIAL_PREFIX")
VERIFIED=dict(request=CLAIM["request"],metadata=metadata,**fresh)
save(root/"assembly-same-host-intent.json", json.dumps(dict(
    request=REQUEST,original=CLAIM["request"],prior_request=FIRST_ASSEMBLY,
    verified_prefix_intervals=fresh["verified_prefix_intervals"])).encode())
'''


def run(publication):
    from stage_sdxl_official_text_encoder import document, send, transport

    folder, repo = original.prior.PACKAGE, original.prior.REPO
    source = Path(__file__).resolve()
    pinned = subprocess.run(["git", "-c", "safe.directory=" + repo.as_posix(), "show",
        publication + ":" + source.relative_to(repo).as_posix()], cwd=repo, capture_output=True, check=True).stdout
    if pinned != source.read_bytes():
        raise ValueError("published same-host assembler must match")
    original.read_pinned(folder / "stage_bound_tail.py", SENDER_SHA)
    claim = json.loads(original.read_pinned(folder / "claim.json", original.CLAIM_SHA))
    output = original.prior.PRIVATE / original.CHANNEL_NAMESPACE
    plan = original.read_pinned(output / "plan.json", PLAN_SHA)
    plan_data = json.loads(plan)
    first = json.loads((output / "assembly-outcome.json").read_bytes())
    if (first["request"], first["rc"], first["remote_received"], first["remote_outcome"]) != (
            FIRST_ASSEMBLY, 1, True, "UNKNOWN"):
        raise ValueError("exact previous delivery receipt required")
    for i, part in enumerate(plan_data["parts"]):
        record = json.loads((output / f"part-{i}-outcome.json").read_bytes())
        response = record["response"]
        if record["remote_outcome"] != "RESPONSE_OBSERVED" or (
                response["index"], response["bytes"], response["SHA256"]) != (i, part["bytes"], part["SHA256"]):
            raise ValueError("exact positive acknowledgement of every original part required")
    if original.ASSEMBLY.count(ANCHOR) != 1:
        raise ValueError("frozen assembly entry changed")
    assembly = original.COMMON + original.ASSEMBLY.replace(ANCHOR, RECHECK.rstrip(), 1)
    request = uuid5(UUID(claim["request"]), "existing-tail-same-host-assembly").hex
    modules = [(name, original.read_pinned(repo / claim["public_modules"][name]["path"],
                claim["public_modules"][name]["SHA256"])) for name in (
                "probe_hymotion_official_clip_range", "inspect_hymotion_clip_text_weight_ranges",
                "assemble_hymotion_clip_text_safetensors")]
    variables = dict(REQUEST=request, PLAN=plan, CLAIM=claim, CLAIM_SHA=original.CLAIM_SHA,
                     INTENT_SHA=INTENT_SHA, FIRST_ASSEMBLY=FIRST_ASSEMBLY,
                     NAMESPACE=original.CHANNEL_NAMESPACE, MODULES=modules,
                     RECEIVER=original.read_pinned(folder / "receive_once.py", original.RECEIVER_SHA))
    program = "\n".join(f"{k}={v!r}" for k, v in variables.items()) + f'''
import json
try:
    exec(compile({assembly!r}, "<same-host frozen CLIP assembly>", "exec"), globals())
except Exception as error:
    print(json.dumps(dict(request=REQUEST,error_type=type(error).__name__,failure=str(error)[:180])),flush=True)
'''
    result = send(transport(), request=request, program=program, data=b"", authority_seconds=22,
                  outcome_seconds=285, send_token=output / "assembly-same-host-send.json")
    with (output / "assembly-same-host-outcome.json").open("xb") as stream:
        stream.write(document(result))
    print(json.dumps(dict(request=request, disposition=result["remote_outcome"],
                          response=result["response"]), sort_keys=True), flush=True)
    response = result["response"] or {}
    return 0 if (result["remote_outcome"] == "RESPONSE_OBSERVED"
                 and response.get("installation", {}).get("request") == claim["request"]
                 and response["installation"].get("event") == "COMPLETE") else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publication", required=True)
    raise SystemExit(run(parser.parse_args().publication))
