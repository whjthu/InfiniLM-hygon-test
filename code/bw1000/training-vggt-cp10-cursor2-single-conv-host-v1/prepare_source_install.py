"""Prepare or explicitly send one pinned source-only VGGT installation."""

import argparse
from base64 import b64decode, b64encode
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import runpy
import subprocess
import sys
from uuid import uuid4


MANIFEST = "11296bedf03dc07d9288fe9e1eb8c8335b8e756970a7970cefec701e4aa93dac"
RUNTIME_NAME = "vggt-cp10-cursor2-single-conv-host-v1-verified"
NAMESPACE = "vggt-cp10-cursor2-conv-n01"
PROJECT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
PACKET_LIMIT = 280_000
BOUND_LIMIT = 560_000
REQUEST_PATTERN = re.compile(r"[a-f0-9]{32}")
OWNER_UID = 154459


def require(condition, label):
    if not condition:
        raise ValueError(label)


def wire(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def pin(data):
    return {"bytes": len(data), "SHA256": sha256(data).hexdigest()}


def write_once(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def verify_packet(packet):
    require(len(packet) <= PACKET_LIMIT, "bounded VGGT code packet")
    obj = json.loads(packet)
    require(set(obj) == {"request", "manifest", "members", "release_probe"}
            and REQUEST_PATTERN.fullmatch(obj["request"]),
            "exact fresh business request")
    manifest = b64decode(obj["manifest"], validate=True)
    require(pin(manifest)["SHA256"] == MANIFEST, "exact VGGT runtime manifest")
    references = json.loads(manifest)
    require(len(references) == 19 and set(references) == set(obj["members"]), "exact 19-member package")
    decoded = {}
    for name, value in obj["members"].items():
        relative = PurePosixPath(name)
        require(not relative.is_absolute() and relative.as_posix() == name and ".." not in relative.parts
                and "\\" not in name, "canonical runtime source member")
        raw = b64decode(value, validate=True)
        require(pin(raw) == references[name], "runtime bytes differ: " + name)
        decoded[name] = raw
    release_probe = b64decode(obj["release_probe"], validate=True)
    require(0 < len(release_probe) <= 16 << 10, "bounded separate physical release helper")
    compile(release_probe, "release_probe.py", "exec")
    return obj["request"], manifest, decoded, release_probe


def packet_for(runtime, request):
    manifest = (runtime / "SOURCE_FILES.json").read_bytes()
    references = json.loads(manifest)
    probe = Path(__file__).resolve().with_name("release_probe.py").read_bytes()
    packet = wire(dict(request=request, manifest=b64encode(manifest).decode("ascii"),
                       release_probe=b64encode(probe).decode("ascii"),
                       members={name: b64encode((runtime / name).read_bytes()).decode("ascii")
                                for name in references}))
    verify_packet(packet)
    return packet


def source_namespace(parent, request):
    return parent / (NAMESPACE + "-" + request[:12] + "-upload")


def install(packet, *, project=PROJECT):
    request, manifest, members, release_probe = verify_packet(packet)
    incoming = project / "incoming"
    results = project / "results"
    require(incoming.is_dir() and incoming.resolve(strict=True) == incoming, "canonical project incoming")
    require(results.is_dir() and results.resolve(strict=True) == results, "canonical project results")
    future = results / (NAMESPACE + "-" + request[:12])
    require(not os.path.lexists(future), "existing diagnostic namespace: reconcile original")
    destination = source_namespace(incoming, request)
    destination.mkdir(mode=0o700)
    write_once(destination / "install-intent.json", wire(dict(business_request=request, packet=pin(packet))))
    for name, data in {**members, "SOURCE_FILES.json": manifest}.items():
        path = destination / name
        path.parent.mkdir(exist_ok=True)
        write_once(path, data)
    require(all((destination / name).read_bytes() == data for name, data in members.items()),
            "installed runtime exact bytes")
    require((destination/"SOURCE_FILES.json").read_bytes() == manifest, "installed exact runtime manifest")
    write_once(destination/"release_probe.py", release_probe)
    require((destination/"release_probe.py").read_bytes() == release_probe, "installed physical release helper")
    result = dict(business_request=request, upload_root=destination.as_posix(), staged_root=future.as_posix(),
                  source_manifest_SHA256=MANIFEST, installed_members=len(members),
                  release_probe=pin(release_probe),
                  stage_executed=False, Slurm_submissions=0, no_replay=True)
    write_once(destination / "installed.json", wire(result))
    return result


def stage_command(destination, request):
    return ["/usr/local/python3.12/bin/python3", "-I", "-S", "-B", (destination / "host.py").as_posix(), "stage",
            "--request", request, "--manifest-sha", MANIFEST]


def prepare(repo, request, output):
    runtime = repo / "local-only" / RUNTIME_NAME
    packet = packet_for(runtime, request)
    receiver = Path(__file__).read_bytes()
    sample = "REQUEST=" + repr("f" * 32) + "\n" + receiver.decode("utf8")
    outer_bytes = len(b64encode(wire(dict(program=sample, data=b64encode(packet).decode("ascii")))))
    require(outer_bytes <= BOUND_LIMIT, "bounded authenticated outer payload")
    output.mkdir(mode=0o700)
    write_once(output / "install.packet.json", packet)
    destination = source_namespace(PROJECT/"incoming", request)
    summary = dict(business_request=request, source_manifest_SHA256=MANIFEST, source_members=19,
                   source_packet=pin(packet), receiver=pin(receiver), authenticated_wire_bytes=outer_bytes,
                   upload_root=destination.as_posix(), stage_command=stage_command(destination, request),
                   actual_remote_sends=0, actual_Slurm_submissions=0, no_replay=True)
    write_once(output / "plan.json", wire(summary))
    return summary


def send(repo, directory, publication):
    require(re.fullmatch(r"[a-f0-9]{40}", publication), "exact published source revision")
    program_path = Path(__file__).resolve()
    plan = json.loads((directory/"plan.json").read_bytes())
    raw = program_path.read_bytes()
    package = program_path.parent
    for name in ("prepare_source_install.py", "policy.py", "render.py", "release_probe.py"):
        path = package / name
        blob = subprocess.check_output(["git", "-c", "safe.directory="+repo.as_posix(),
            "show", publication+":"+path.relative_to(repo).as_posix()], cwd=repo,
            stderr=subprocess.PIPE, timeout=8)
        require(path.read_bytes() == blob, "published source differs: " + name)
    guest = package.with_name("training-vggt-cp10-cursor2-single-conv-guest-v1")
    for name in ("guest.py", "provider.py"):
        path = guest/name
        blob = subprocess.check_output(["git", "-c", "safe.directory="+repo.as_posix(),
            "show", publication+":"+path.relative_to(repo).as_posix()], cwd=repo,
            stderr=subprocess.PIPE, timeout=8)
        require(path.read_bytes() == blob, "published guest differs: " + name)
    packet = (directory/"install.packet.json").read_bytes()
    business, _, _, release_probe = verify_packet(packet)
    require(pin(packet) == plan["source_packet"] and pin(raw) == plan["receiver"]
            and business == plan["business_request"] and release_probe == (package/"release_probe.py").read_bytes(),
            "prepared envelope changed")
    transport = runpy.run_path(str(repo / "local-only/run-cluster-workbench-local-observation.py"))
    request = uuid4().hex
    intent = directory/"transport-intent.json"
    write_once(intent, wire(dict(transport_request=request, business_request=business,
                                 source_packet=pin(packet), publication=publication, no_replay=True)))
    outcome = transport["client"].send(transport["verified_l20_transport"](), request=request,
            program=f"REQUEST={request!r}\n"+raw.decode("utf8"), data=packet,
            send_token=directory/"transport-send.json", authority_seconds=16, outcome_seconds=30)
    write_once(directory/"transport-outcome.json", wire(outcome))
    return outcome


def main():
    if "REQUEST" in globals():
        require(os.getuid() == OWNER_UID, "exact project login owner")
        os.umask(0o077)
        body = sys.stdin.buffer.read(PACKET_LIMIT + 1)
        print(wire(dict(request=REQUEST, **install(body))).decode(), end="", flush=True)
        return
    repo = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    build = sub.add_parser("prepare")
    build.add_argument("--request", required=True)
    build.add_argument("--out", type=Path, required=True)
    publish = sub.add_parser("send")
    publish.add_argument("--prepared", type=Path, required=True)
    publish.add_argument("--publication", required=True)
    args = parser.parse_args()
    result = prepare(repo, args.request, args.out) if args.mode == "prepare" else send(repo, args.prepared, args.publication)
    print(wire(result).decode(), end="")


if __name__ == "__main__":
    main()
