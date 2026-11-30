"""Complete the frozen HY-Motion CLIP-L text derivative through the bound project channel."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from uuid import UUID, uuid5

import launch_once as prior


CLAIM_SHA = "467bb015af37b3a8b81ae9cba20ca5d2542a9dd50fe7162de10840eb80e3b80c"
RECEIVER_SHA = "7652db9cb2589579fdf7e31f140ce6211252dd92b375a83fd35bbad37dcd776c"
ORIGINAL_SENDER_SHA = "4d86386a1d8e1e29c32c7e938a87ddc6394af03da8eb675fef4f28f3cd9fac90"
PREFLIGHT = "hymotion-clip-retained-prefix-module-closure-d2bd30a3d1e14d7c8731e5de6770f8ea.json"
PREFLIGHT_SHA = "45724e635dde724de7aca207ddab477ca27b30190534f37a54b34cc492173160"
PART_SIZE = 10 << 20
CHANNEL_NAMESPACE = "hymotion-clip-text-suffix-bound-v1"

COMMON = '''import io,json,os,signal,sys
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from contextlib import redirect_stdout

def need(ok, reason):
    if not ok:
        raise ValueError(reason)

def digest(value):
    return sha256(value).hexdigest()

def save(path, content):
    with path.open("xb") as out:
        out.write(content)
        out.flush()
        os.fsync(out.fileno())

def response(**kwargs):
    print(json.dumps(dict(request=REQUEST, **kwargs), sort_keys=True), flush=True)

def assembly_module(name, source):
    m=ModuleType(name)
    m.__file__=name+".py"
    sys.modules[name]=m
    exec(compile(source,m.__file__,"exec"),vars(m))
    return m

def namespace():
    project=Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
    target=Path(CLAIM["destination"])
    incoming=target.with_name("."+target.name+".incoming-"+CLAIM["request"])
    need(not target.exists() and not incoming.exists(), "EXACT_DERIVATIVE_ALREADY_HAS_TARGET_STATE")
    root=project/"incoming"/NAMESPACE
    need(root.parent.resolve(strict=True)==root.parent, "CANONICAL_PROJECT_INCOMING")
    return root
'''

PART = '''os.umask(0o077)
root=namespace()
if INDEX==0:
    root.mkdir(mode=0o700)
    save(root/"plan.json", PLAN)
need(root.resolve(strict=True)==root and root.stat().st_uid==os.geteuid()
     and root.stat().st_mode & 0o777==0o700 and (root/"plan.json").read_bytes()==PLAN, "EXACT_BOUND_TAIL_PLAN")
part=json.loads(PLAN)["parts"][INDEX]
raw=sys.stdin.buffer.read(part["bytes"]+1)
need(len(raw)==part["bytes"] and digest(raw)==part["SHA256"], "EXACT_BOUND_TAIL_PART")
save(root/("part-%02d.bin"%INDEX),raw)
response(index=INDEX,bytes=len(raw),SHA256=digest(raw))
'''

ASSEMBLY = '''root=namespace()
need(root.resolve(strict=True)==root and root.stat().st_uid==os.geteuid()
     and root.stat().st_mode & 0o777==0o700 and (root/"plan.json").read_bytes()==PLAN, "EXACT_BOUND_TAIL_PLAN")
parts=json.loads(PLAN)["parts"]
raw=io.BytesIO()
for index, part in enumerate(parts):
    with (root/("part-%02d.bin"%index)).open("rb") as data:
        value=data.read(part["bytes"]+1)
    need(len(value)==part["bytes"] and digest(value)==part["SHA256"], "EXACT_ASSEMBLY_PART")
    raw.write(value)
payload=raw.getbuffer()
need(len(payload)==71856+CLAIM["source_ranges"][-1]["bytes"]
     and digest(payload[:71856])==CLAIM["official_header_SHA256"]
     and digest(payload[71856:])==CLAIM["source_ranges"][-1]["SHA256"], "EXACT_OFFICIAL_HEADER_AND_SUFFIX")
del payload
raw.seek(0)
for name, source in MODULES:
    assembly_module(name,source)
receiver=assembly_module("frozen_clip_text_receiver", RECEIVER)
save(root/"assembly-intent.json", json.dumps(dict(request=REQUEST,original=CLAIM["request"])).encode())
events=io.StringIO()
signal.signal(signal.SIGALRM,receiver.expired)
signal.alarm(receiver.BUDGET)
try:
    with redirect_stdout(events):
        rc=receiver.install(CLAIM, CLAIM_SHA, VERIFIED, raw)
finally:
    signal.alarm(0)
values=[json.loads(line) for line in events.getvalue().splitlines()]
need(rc==0 and [v["event"] for v in values]==["READY","COMPLETE"]
     and all(v["request"]==CLAIM["request"] for v in values), "EXACT_FROZEN_INSTALL_COMPLETION")
response(installation=values[-1],source_tail_bytes=CLAIM["source_ranges"][-1]["bytes"])
'''


def read_pinned(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("frozen dependency bytes changed")
    return raw


def run(publication):
    from stage_sdxl_official_text_encoder import document, send, transport

    repo, folder = prior.REPO, prior.PACKAGE
    relative = Path(__file__).resolve().relative_to(repo).as_posix()
    tracked = subprocess.run(["git", "-c", "safe.directory=" + repo.as_posix(), "show", publication + ":" + relative],
                             cwd=repo, capture_output=True, check=True).stdout
    if tracked != Path(__file__).read_bytes():
        raise ValueError("published staging source must match")
    claim = json.loads(read_pinned(folder / "claim.json", CLAIM_SHA))
    read_pinned(folder / "launch_once.py", ORIGINAL_SENDER_SHA)
    receiver = read_pinned(folder / "receive_once.py", RECEIVER_SHA)
    preflight = json.loads(read_pinned(prior.PRIVATE / PREFLIGHT, PREFLIGHT_SHA))
    if preflight["remote_outcome"] != "RESPONSE_OBSERVED" or preflight["authority_verified"] is not True:
        raise ValueError("positive retained scope observation required")
    observed = preflight["response"]["observation"]
    if (not observed["original_verified_timeout"] or observed["target_present"] or observed["original_derivative_pending"]
            or observed["metadata"] != claim["metadata"] or observed["verified_prefix_intervals"] != claim["source_ranges"][:2]):
        raise ValueError("frozen original source and destination preflight differs")
    observed = dict(observed, request=claim["request"])
    modules = [(name, read_pinned(repo / claim["public_modules"][name]["path"], claim["public_modules"][name]["SHA256"]))
               for name in ("probe_hymotion_official_clip_range", "inspect_hymotion_clip_text_weight_ranges",
                            "assemble_hymotion_clip_text_safetensors")]
    tail = io.BytesIO()
    prior.transfer_tail(claim, tail, time.monotonic() + 80)
    payload = prior.same_header(claim) + tail.getvalue()
    parts = [payload[i:i+PART_SIZE] for i in range(0, len(payload), PART_SIZE)]
    plan = document(dict(request=claim["request"], publication=publication, preflight_sha256=PREFLIGHT_SHA,
                         parts=[dict(bytes=len(part), SHA256=sha256(part).hexdigest()) for part in parts]))
    output = prior.PRIVATE / CHANNEL_NAMESPACE
    output.mkdir()
    with (output / "plan.json").open("xb") as file:
        file.write(plan)
    records = [(f"part-{i}", dict(INDEX=i), PART, part) for i, part in enumerate(parts)]
    records.append(("assembly", dict(MODULES=modules, RECEIVER=receiver, VERIFIED=observed, CLAIM_SHA=CLAIM_SHA),
                    ASSEMBLY, b""))
    ssh = transport()
    for label, extra, operation, raw in records:
        request = uuid5(UUID(claim["request"]), CHANNEL_NAMESPACE + "-" + label).hex
        variables = dict(REQUEST=request, PLAN=plan, CLAIM=claim, NAMESPACE=CHANNEL_NAMESPACE, **extra)
        program = "\n".join(f"{k}={v!r}" for k, v in variables.items()) + "\n" + COMMON + operation
        result = send(ssh, request=request, program=program, data=raw, packet_cap=24 << 20,
                      authority_seconds=22, write_seconds=135, outcome_seconds=255,
                      send_token=output / f"{label}-send.json")
        with (output / f"{label}-outcome.json").open("xb") as file:
            file.write(document(result))
        print(json.dumps(dict(label=label, request=request, disposition=result["remote_outcome"],
                              response=result["response"]), sort_keys=True), flush=True)
        if result["remote_outcome"] != "RESPONSE_OBSERVED":
            raise RuntimeError("reconcile the original bound request; no automatic resubmission")
        value = result["response"]
        if label == "assembly":
            if (value["installation"]["request"] != claim["request"]
                    or value["installation"]["event"] != "COMPLETE"
                    or value["source_tail_bytes"] != claim["source_ranges"][-1]["bytes"]):
                raise ValueError("installed receiver identity differs")
        elif (value["index"], value["bytes"], value["SHA256"]) != (extra["INDEX"], len(raw), sha256(raw).hexdigest()):
            raise ValueError("part acknowledgement differs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--publication", required=True)
    run(cli.parse_args().publication)
