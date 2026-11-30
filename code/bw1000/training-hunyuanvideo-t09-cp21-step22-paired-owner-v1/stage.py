"""Review or exclusively stage a flat source-only package via the bound HOST transport."""
import argparse
from base64 import b64decode, b64encode
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
ORIGINAL = "5fa3146bb23d492db044073fafedc0a2"
APPROVAL = "SOLE_ROOT_AFTER_FRESH_N13_CP22_PAIR_PLACEMENT"
PARENT, NODE = "1103606", "f13r3n13"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(packet, request, manifest_sha, claim_sha, publication):
    need(re.fullmatch("[a-f0-9]{32}", request) and request[:12] not in {ORIGINAL[:12], "01dfca6e9b70"}
         and re.fullmatch("[a-f0-9]{40}", publication) and packet["request"] == request
         and packet["publication"] == publication and packet["manifest_SHA256"] == manifest_sha
         and packet["claim_SHA256"] == claim_sha, "EXACT_NEW_PUBLISHED_CP22_STAGE_BINDING")
    files = {name: b64decode(body, validate=True) for name, body in packet["source"].items()}
    for name, data in files.items():
        need(re.fullmatch(r"[A-Za-z0-9_.-]+", name) and name not in (".", "..")
             and 0 < len(data) <= 1 << 20, "EXACT_FLAT_BOUNDED_CP22_SOURCE")
    manifest, claim = files["SOURCE_FILES.json"], files["CLAIM.json"]
    need(sha256(manifest).hexdigest() == manifest_sha and sha256(claim).hexdigest() == claim_sha,
         "EXACT_ORIGINAL_STAGE_PINS")
    expected = json.loads(manifest)["files"]
    need(set(expected) == set(files) - {"SOURCE_FILES.json"} and len(expected) == 38
         and all(expected[name] == dict(bytes=len(files[name]), SHA256=sha256(files[name]).hexdigest()) for name in expected),
         "EXACT_CLOSED_CP22_STAGE_INVENTORY")
    label = "training-hunyuanvideo-t09-cp22-pair-" + request[:12]
    claim = json.loads(claim)
    need((claim["request_id"], claim["label"], claim["parent"], claim["node"], claim["state"]) ==
         (request, label, PARENT, NODE, APPROVAL) and claim["checkpoint_steps"] == [22]
         and claim["GPU_GO"] is claim["root_GO"] is claim["training_GO"] is True
         and claim["planned_optimizer_updates"] == 2 and claim["original_replay"] is False,
         "EXACT_APPROVED_NOT_DISPATCHED_CP22_SOURCE")
    return label, files


def pack(directory, request, publication):
    manifest = (directory / "SOURCE_FILES.json").read_bytes()
    expected = json.loads(manifest)["files"]
    source = {"SOURCE_FILES.json": manifest, **{name: (directory / name).read_bytes() for name in expected}}
    out = dict(request=request, publication=publication, manifest_SHA256=sha256(manifest).hexdigest(),
               claim_SHA256=sha256(source["CLAIM.json"]).hexdigest(),
               source={name: b64encode(data).decode() for name, data in source.items()})
    verify(out, request, out["manifest_SHA256"], out["claim_SHA256"], publication)
    return out


def wire_packet(directory, request, publication, transport_request, destination):
    need(re.fullmatch("[a-f0-9]{32}", transport_request) and transport_request != request,
         "EXACT_DISTINCT_CP22_SOURCE_STAGE_TRANSPORT")
    packet = pack(directory, request, publication)
    argv = dict(request=request, manifest_sha=packet["manifest_SHA256"], claim_sha=packet["claim_SHA256"],
                publication=publication)
    source = Path(__file__).read_text(encoding="utf-8").split('\nif __name__ == "__main__":\n')
    need(len(source) == 2, "EXACT_STAGE_PROGRAM_ANCHOR")
    suffix = '''
from types import SimpleNamespace

try:
    raw = sys.stdin.buffer.read((2 << 20) + 1)
    need(0 < len(raw) <= 2 << 20, "BOUNDED_CP22_OWNER_STAGE_PACKET")
    reply = stage(json.loads(raw), SimpleNamespace(**STAGE_ARGS))
except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
    reply = dict(source_manifest_staged=False, failure_type=type(error).__name__,
                 failure_SHA256=sha256(str(error).encode()).hexdigest(), no_replay=True)
print(json.dumps(dict(reply, request=TRANSPORT_REQUEST), sort_keys=True), flush=True)
'''
    program = f"STAGE_ARGS={argv!r}\nTRANSPORT_REQUEST={transport_request!r}\n" + source[0] + "\n" + suffix
    compile(program, "<CP22 bound stage program>", "exec")
    documents = lambda value: (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
    data = documents(packet)
    outer = b64encode(documents(dict(program=program, data=b64encode(data).decode())))
    need(len(outer) <= 560000, "EXACT_EXISTING_BOUND_TRANSPORT_CAP")
    destination.mkdir(mode=0o700)
    for name, raw in (("program.py", program.encode()), ("data.json", data)):
        with (destination / name).open("xb") as out:
            out.write(raw)
    return dict(argv, transport_request=transport_request, wire_bytes=len(outer),
                program_SHA256=sha256(program.encode()).hexdigest(), data_SHA256=sha256(data).hexdigest(),
                actual_scheduler_submissions=0)


def stage(packet, args):
    label, files = verify(packet, args.request, args.manifest_sha, args.claim_sha, args.publication)
    need(os.getuid() == 154459 and not os.environ.get("SLURM_STEP_ID"), "EXACT_PROJECT_LOGIN_SOURCE_STAGE")
    base = ROOT / "results"
    need(base.resolve(strict=True) == base, "EXACT_PROJECT_SOURCE_STAGE_DIRECTORY")
    target = base / label
    result = subprocess.run(["sacct", "-nP", "-j", PARENT, "-S", "2026-11-29T00:00:00",
                             "-o", "JobIDRaw,JobName%120"], capture_output=True, timeout=8, check=True,
                            env={**os.environ, "TZ": "UTC", "LC_ALL": "C"})
    need(0 < len(result.stdout) <= 2 << 20, "EXACT_CURRENT_ACCOUNTING_FOR_STAGE")
    for line in result.stdout.decode().splitlines():
        _, name = line.split("|")
        need(not (name == label or name.startswith(label + "-")), "NO_PRIOR_CP22_LABEL")
    os.umask(0o077)
    target.mkdir(mode=0o700)
    stamp = dict(request_id=args.request, publication=args.publication, manifest_SHA256=args.manifest_sha,
                 claim_SHA256=args.claim_sha, source_only=True, scheduler_submissions=0, no_replay=True)
    def save(path, raw):
        with path.open("xb") as out:
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
    save(target / "source-stage-intent.json", json.dumps(stamp, sort_keys=True).encode() + b"\n")
    directory = target / "src"
    directory.mkdir(mode=0o700)
    for name, raw in files.items():
        save(directory / name, raw)
    observed = {file.name: file.read_bytes() for file in directory.iterdir()}
    need(observed == files, "EXACT_POST_STAGE_ONSITE_SOURCE_READBACK")
    receipt = dict(stamp, source_manifest_staged=True, staged_files=len(files)-1, path=str(directory))
    save(target / "source-stage.json", json.dumps(receipt, sort_keys=True).encode() + b"\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("pack", "wire", "stage"):
        args = modes.add_parser(mode)
        args.add_argument("--request", required=True)
        args.add_argument("--publication", required=True)
        if mode in {"pack", "wire"}:
            args.add_argument("--package", type=Path, required=True)
            if mode == "wire":
                args.add_argument("--transport-request", required=True)
                args.add_argument("--out", type=Path, required=True)
        else:
            args.add_argument("--manifest-sha", required=True)
            args.add_argument("--claim-sha", required=True)
    args = parser.parse_args()
    if args.mode == "pack":
        value = pack(args.package, args.request, args.publication)
    elif args.mode == "wire":
        value = wire_packet(args.package, args.request, args.publication, args.transport_request, args.out)
    else:
        raw = sys.stdin.buffer.read((2 << 20) + 1)
        need(0 < len(raw) <= 2 << 20, "BOUNDED_CP22_OWNER_STAGE_PACKET")
        value = stage(json.loads(raw), args)
    print(json.dumps(value, sort_keys=True, allow_nan=False))
