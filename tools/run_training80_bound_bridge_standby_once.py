"""Admit a named standby wave and use the published compute bridge once."""

import argparse
from base64 import b64decode, b64encode
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import time
from uuid import uuid4

from collect_training80_dispatch_snapshot import receive
from prepare_training80_vggt_admission import published
from run_hygon_bound_payload import document, send
from stage_sdxl_official_text_encoder import LOCAL, REPO, save, transport
from tuning_queue import user_held_nodes


COLLECTOR = (
    "collect_training80_dispatch_snapshot.py",
    "read_training_slurm_membership.py",
    "sample_training80_busy.py",
    "training_dispatch_allocation.py",
    "tuning_queue.py",
)
LEDGER_SHA = "11d4cc4798f6533dc4bcf31d82dc2c206035aa498ab3842878a7cb56d688f71d"
PCI_SHA = "df2b483f320d54383a2ccaf6e80eab3a69e6efbb3f0caf6d7292c56eb96f9b39"
STANDBY = REPO / "code/bw1000/fleet-dcu-standby-v2"
BRIDGE = REPO / "code/bw1000/fleet-dcu-standby-compute-bridge-v1"
CONTROL_NODE = "f12r2n13"
BRIDGE_ENTRY = """
import sys
sys.argv = ["bridge.py", "start", "--launch-only"]
"""

REMOTE_PROBE = """
from base64 import b64decode, b64encode
import gzip, json, os, re, subprocess, sys
from hashlib import sha256
from pathlib import Path

root = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014/results")
bundle = json.load(sys.stdin)
stage = root / ("training80-replacement-admission-" + REQUEST)
assert os.getuid() == 154459 and re.fullmatch("[a-f0-9]{32}", REQUEST)
assert set(bundle["files"]) == set(bundle["pins"]) == set(EXPECTED)
nodes = bundle["nodes"]
holds = bundle["holds"]
assert 1 <= len(nodes) == len(set(nodes)) <= 8
assert not set(nodes) & (set(holds) | {CONTROL_NODE})
assert all(re.fullmatch(r"f[0-9]{2}r[0-9]+n[0-9]{2}", node) for node in nodes + holds)
files = {name: b64decode(value, validate=True) for name, value in bundle["files"].items()}
assert all(sha256(raw).hexdigest() == bundle["pins"][name] for name, raw in files.items())
assert bundle["pins"]["ledger.json"] == LEDGER_SHA and bundle["pins"]["pci.json"] == PCI_SHA
stage.mkdir(mode=0o700)
for name, raw in files.items():
    with (stage / name).open("xb") as out:
        out.write(raw)
command = [sys.executable, "-B", str(stage / "collect_training80_dispatch_snapshot.py"), "collect", REQUEST,
           str(stage / "ledger.json"), str(stage / "pci.json"), PCI_SHA, "--priority-only", "--strict-priority-only",
           *("--priority-node=" + node for node in nodes), *("--held-node=" + node for node in holds)]
result = subprocess.run(command, capture_output=True, timeout=53)
for name, raw in (("stdout.json", result.stdout), ("stderr.private", result.stderr)):
    with (stage / name).open("xb") as out:
        out.write(raw)
compact = b64encode(gzip.compress(result.stdout, mtime=0)).decode()
assert len(compact) <= 120000
print(json.dumps(dict(request=REQUEST, collector_rc=result.returncode, compressed_receipt=compact,
                      raw_SHA256=sha256(result.stdout).hexdigest(), stderr_SHA256=sha256(result.stderr).hexdigest())))
"""


def pin(data):
    return sha256(data).hexdigest()


def checked_source(publication):
    paths = [REPO / "tools" / name for name in (*COLLECTOR, Path(__file__).name)]
    paths.extend(STANDBY / name for name in ("CLAIM.json", "worker.py", "controller.py", "dispatch.py"))
    paths.extend(BRIDGE / name for name in ("CLAIM.json", "bridge.py"))
    ledger = REPO / "coordination/training/training80-replacement1194900-node-task-map-v1.json"
    paths.extend((ledger, REPO / "coordination/training/user-slurm-node-holds.json",
                  REPO / "coordination/training/infiniops-slurm-node-hold.json"))
    published(REPO, publication, [path.relative_to(REPO).as_posix() for path in paths])
    body = {name: (REPO / "tools" / name).read_bytes() for name in COLLECTOR}
    body["ledger.json"] = ledger.read_bytes()
    body["pci.json"] = (LOCAL / "training80-replacement1194900-pci-pins-v1.json").read_bytes()
    if pin(body["ledger.json"]) != LEDGER_SHA or pin(body["pci.json"]) != PCI_SHA:
        raise ValueError("frozen roster or PCI reference changed")
    return body


def envelope(path, request, data, program, *, name, authority, result_seconds):
    result = send(transport(), request=request, program="REQUEST=" + repr(request) + "\n" + program,
                  data=document(data), send_token=path / (name + "-send.json"),
                  authority_seconds=authority, outcome_seconds=result_seconds, write_seconds=5)
    save(path / (name + ".json"), document(result))
    return result


def run(nodes, publication):
    holds = user_held_nodes(REPO)
    if set(nodes) & (holds | {CONTROL_NODE}):
        raise ValueError("standby targets intersect a user or control reservation")
    files = checked_source(publication)
    request = uuid4().hex
    path = LOCAL / ("training80-bound-bridge-standby-" + request)
    path.mkdir()
    save(path / "intent.json", document(dict(probe_request=request, publication=publication, nodes=nodes)))
    print(json.dumps(dict(probe_request=request, nodes=nodes)), flush=True)
    bundle = dict(files={name: b64encode(raw).decode() for name, raw in files.items()},
                  pins={name: pin(raw) for name, raw in files.items()}, nodes=nodes, holds=sorted(holds))
    probe = (f"EXPECTED={tuple(files)!r}\nLEDGER_SHA={LEDGER_SHA!r}\nPCI_SHA={PCI_SHA!r}\n"
             f"CONTROL_NODE={CONTROL_NODE!r}\n" + REMOTE_PROBE)
    started = time.monotonic()
    observation = envelope(path, request, bundle, probe, name="probe", authority=18, result_seconds=60)
    row = observation["response"]
    if observation["remote_outcome"] != "RESPONSE_OBSERVED" or row["collector_rc"] != 0:
        return dict(probe_request=request, probe_outcome=observation["remote_outcome"], actual_GPU_steps=0,
                    collector_rc=row["collector_rc"] if row else None)
    raw = gzip.decompress(b64decode(row["compressed_receipt"], validate=True))
    if pin(raw) != row["raw_SHA256"]:
        raise ValueError("authenticated physical receipt differs")
    receipt = receive(raw, started, request)
    save(path / "physical.json", document(receipt))
    if receipt["device_probe_scope"] != "PRIORITY_ONLY" or any(
        entry["device_probe_observed"] and node not in nodes for node, entry in receipt["nodes"].items()
    ):
        return dict(probe_request=request, probe_outcome="NO_ELIGIBLE_NAMED_TARGET", actual_GPU_steps=0)
    loader = spec_from_file_location("pinned_standby_dispatch", STANDBY / "dispatch.py")
    dispatch = module_from_spec(loader)
    loader.loader.exec_module(dispatch)
    original = uuid4().hex
    try:
        entry, intent, cutoff = dispatch.build(receipt, publication, original, 10800)
    except ValueError as exc:
        return dict(probe_request=request, probe_outcome="NO_ADMISSION", reason=str(exc), actual_GPU_steps=0)
    bridge = (BRIDGE / "bridge.py").read_bytes()
    bridge_claim = json.loads((BRIDGE / "CLAIM.json").read_bytes())
    if pin(bridge) != bridge_claim["bridge_SHA256"] or not set(intent["nodes"]) <= set(nodes):
        raise ValueError("published bridge or selected resource scope differs")
    # Include the full authority and write allowance in the local receipt lifetime.
    if time.monotonic() + 13 >= cutoff:
        return dict(probe_request=request, probe_outcome="ADMISSION_EXPIRED_BEFORE_DISPATCH", actual_GPU_steps=0)
    save(path / "bridge-intent.json", document(intent))
    print(json.dumps(dict(probe_request=request, bridge_request=original, admitted_nodes=intent["nodes"])), flush=True)
    packet = dict(request=original, entry=b64encode(entry).decode(), bridge=b64encode(bridge).decode(),
                  entry_SHA256=pin(entry), bridge_SHA256=pin(bridge))
    result = envelope(path, original, packet, BRIDGE_ENTRY + bridge.decode(),
                      name="bridge", authority=8, result_seconds=45)
    return dict(probe_request=request, bridge_request=original, requested_cards=intent["requested_cards"],
                transport_outcome=result["remote_outcome"], reply=result["response"], actual_GPU_steps=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publication")
    parser.add_argument("nodes", nargs="+")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.publication) or not 1 <= len(args.nodes) == len(set(args.nodes)) <= 8:
        parser.error("expected one publication and one to eight distinct project nodes")
    if any(not re.fullmatch(r"f[0-9]{2}r[0-9]+n[0-9]{2}", name) for name in args.nodes):
        parser.error("invalid project node name")
    print(json.dumps(run(args.nodes, args.publication), sort_keys=True))


if __name__ == "__main__":
    main()
