"""Read current Slurm and device evidence before reclaiming named timeout nodes."""

import argparse
from base64 import b64decode, b64encode
from contextlib import contextmanager
import gzip
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import time
from uuid import uuid4

import run_training80_bound_bridge_standby_once as bridge
import training_dispatch_allocation as allocation
from report_training80_backlog import BACKLOG, QUEUE_DB, read_original_holds, read_queue_holds


FROZEN_SELECTION = """
import json, os, pathlib, subprocess, sys, time
import collect_training80_dispatch_snapshot as collector
import training_dispatch_allocation as allocation
request, pci, ledger, scope, holds = sys.argv[1:]
scope = json.loads(scope)
allocation.STALE_STEP_PROBE_SCOPE = collector.STALE_STEP_PROBE_SCOPE = scope
os.environ.update(TZ='UTC', LC_ALL='C', SLURM_TIME_FORMAT='standard')

# Slurm sometimes returns incomplete authority with an rc-0 diagnostic.
# Retry only reads, once, within the original command deadline. The collector
# still applies its original quiet-success checks to the second response.
original_run = subprocess.run
def retry_read(argv, *args, **kwargs):
    # The controller's per-step lookup can print a diagnostic even when its
    # response contains the parent inventory. Request that inventory directly;
    # the unchanged witness selects and validates the exact numbered row.
    if (tuple(argv[:3]) == ('scontrol', 'show', 'step') and len(argv) == 5
            and argv[3] in scope and argv[4] == '--oneliner'):
        argv = (*argv[:3], argv[3].split('.')[0], argv[4])
    started = time.monotonic()
    result = original_run(argv, *args, **kwargs)
    limit = kwargs.get('timeout')
    if argv[0] in {'scontrol', 'squeue', 'sstat', 'sacct'} and result.returncode == 0 and result.stderr and limit:
        remaining = limit - (time.monotonic() - started)
        if remaining > 0.2:
            return original_run(argv, *args, **dict(kwargs, timeout=remaining))
    return result
subprocess.run = retry_read
print(json.dumps(collector.collect(request, pathlib.Path(ledger).read_bytes(),
    json.loads(pathlib.Path(pci).read_bytes()), [43843, 43844],
    priority_nodes=[entry[0] for entry in scope.values()], held_nodes=json.loads(holds),
    stale_step_probe_only=True), allow_nan=False))
"""
CLAIM = "coordination/tasks/training80-verified-timeout-standby-20261202.json"


def scope_from_observation(data, nodes):
    if not 1 <= len(nodes) == len(set(nodes)) <= 4:
        raise ValueError("Use at most four distinct timeout nodes per physical check")
    if (data.get("rc"), data.get("authority_verified"), data.get("remote_outcome")) != (
        0, True, "RESPONSE_OBSERVED",
    ):
        raise ValueError("Expected an authenticated controller, queue and statistics observation")
    rows = data["response"]["details"]
    cpu = "cpu=1,mem=256M,node=1"
    gpu = "cpu=8,gres/dcu=8,mem=16G,node=1"
    scope = {}
    for handle, row in rows.items():
        node = row.get("NodeList")
        if node not in nodes:
            continue
        if (not re.fullmatch(r"(?:1103606|1194900)\.[0-9]+", handle)
            or not re.fullmatch(r"f[0-9]{2}r[0-9]+n[0-9]{2}", node)
            or row.get("State") != "TIMEOUT" or row.get("UserId") != "154459"
            or row.get("StepId") != handle or row.get("stats_rc") != 0
            or not all(row.get(k) is True for k in ("queue_clear", "stats_empty", "stats_quiet"))):
            raise ValueError(f"Incomplete scheduler witness for {node}")
        label = row.get("Name", "")
        if not ((row["TRES"] == cpu and re.fullmatch(r"training80-admit-[a-f0-9]{32}", label))
                or (row["TRES"] == gpu and re.fullmatch(r"training80-dcu-standby-[a-f0-9]{12}-" + node, label))):
            raise ValueError(f"The timeout step on {node} is outside the project standby workflow")
        scope[handle] = (node, label, row["TRES"])
    if sorted(entry[0] for entry in scope.values()) != sorted(nodes):
        raise ValueError("Each target node needs one exact timeout identity")
    return scope


def protected_nodes():
    held = bridge.user_held_nodes(bridge.REPO)
    holds = read_queue_holds(QUEUE_DB)
    jobs = json.loads(BACKLOG.read_bytes())["items"]
    known = {node for job in jobs for node in job["placement"]}
    original, errors, _ = read_original_holds(bridge.REPO, jobs, known, holds)
    if errors:
        raise ValueError("At least one original launch hold cannot be read")
    return (held | {node for row in holds for node in row["nodes"]}
            | {node for row in original.values() for node in row["nodes"]})


@contextmanager
def selected_scope(scope):
    initial = allocation.STALE_STEP_PROBE_SCOPE
    allocation.STALE_STEP_PROBE_SCOPE = scope
    try:
        yield
    finally:
        allocation.STALE_STEP_PROBE_SCOPE = initial


def run(publication, observation, nodes, *, probe_only=False):
    observed = observation.read_bytes()
    scope = scope_from_observation(json.loads(observed), nodes)
    claim = json.loads((bridge.REPO / CLAIM).read_bytes())
    if (claim["GPU_GO"] is not True or claim["source_receipt_SHA256"] != bridge.pin(observed)
            or any(claim["known_stale_steps"].get(handle) != {"node": node, "name": label}
                   for handle, (node, label, _) in scope.items())):
        raise ValueError("Selected observations do not match the published recovery scope")
    protected = protected_nodes()
    if set(nodes) & (protected | {bridge.CONTROL_NODE}):
        raise ValueError("Target intersects a known reservation")
    bridge.published(bridge.REPO, publication, [Path(__file__).relative_to(bridge.REPO).as_posix(), CLAIM])
    files = bridge.checked_source(publication)
    _, _, owners = allocation.allocation(files["ledger.json"])
    request = uuid4().hex
    out = bridge.LOCAL / f"training80-timeout-physical-{request}"
    out.mkdir()
    bundle = dict(files={name: b64encode(raw).decode() for name, raw in files.items()},
                  pins={name: bridge.pin(raw) for name, raw in files.items()}, nodes=nodes,
                  holds=sorted(protected.intersection(owners)), scope=scope)
    request_source = bridge.REMOTE_PROBE.replace(
        'command = [sys.executable, "-B", str(stage / "collect_training80_dispatch_snapshot.py"), "collect", REQUEST,',
        '# Run the pinned collector with the exact selected timeout records.', 1)
    begin = request_source.index('# Run the pinned collector')
    end = request_source.index('result = subprocess.run', begin)
    request_source = (request_source[:begin]
        + 'command = [sys.executable, "-B", "-c", WORKER, REQUEST, str(stage / "pci.json"), '
          'str(stage / "ledger.json"), json.dumps(bundle["scope"]), json.dumps(holds)]\n'
        + request_source[end:]).replace('subprocess.run(command, capture_output=True, timeout=53)',
                                          'subprocess.run(command, capture_output=True, timeout=53, cwd=stage)', 1)
    remote = (f"EXPECTED={tuple(files)!r}\nLEDGER_SHA={bridge.LEDGER_SHA!r}\nPCI_SHA={bridge.PCI_SHA!r}\n"
              f"CONTROL_NODE={bridge.CONTROL_NODE!r}\nWORKER={FROZEN_SELECTION!r}\n" + request_source)
    started = time.monotonic()
    reply = bridge.envelope(out, request, bundle, remote, name="probe", authority=18, result_seconds=65)
    report = reply["response"]
    if reply["remote_outcome"] != "RESPONSE_OBSERVED" or report["collector_rc"] != 0:
        return dict(probe=request, transport=reply["remote_outcome"], launch=False,
                    collector_rc=report["collector_rc"] if report else None)
    raw = gzip.decompress(b64decode(report["compressed_receipt"], validate=True))
    if bridge.pin(raw) != report["raw_SHA256"]:
        raise ValueError("Authenticated device observation digest differs")
    receipt = bridge.receive(raw, started, request)
    bridge.save(out / "physical.json", bridge.document(receipt))
    with selected_scope(scope):
        witness = allocation.stale_step_projection(receipt)
        clean = sorted(node for node, row in witness.items()
            if row["physical_probe_witness_complete"] and all(receipt["nodes"][node].get(k) is True
                for k in ("KFD_clean", "PID_clean", "ports_clean")))
        if probe_only or not clean:
            return dict(probe=request, clean=clean, launch=False,
                        device={node:receipt["nodes"][node]["probe_error"] for node in nodes})
        loader = spec_from_file_location("pinned_standby_dispatch", bridge.STANDBY / "dispatch.py")
        dispatch = module_from_spec(loader)
        loader.loader.exec_module(dispatch)
        original = uuid4().hex
        entry, intent, cutoff = dispatch.build(receipt, publication, original, 10800, recover_timeouts=True)
    if not set(intent["nodes"]) <= set(clean) or set(intent["nodes"]) & protected_nodes():
        raise ValueError("Standby target drifted from its current device proof or hold")
    if time.monotonic() + 13 >= cutoff:
        return dict(probe=request, clean=clean, launch=False, reason="PROBE_EXPIRED_BEFORE_SEND")
    bridge.save(out / "bridge-intent.json", bridge.document(intent))
    source = (bridge.BRIDGE / "bridge.py").read_bytes()
    claim = json.loads((bridge.BRIDGE / "CLAIM.json").read_bytes())
    if bridge.pin(source) != claim["bridge_SHA256"]:
        raise ValueError("Frozen compute bridge digest differs")
    packet = dict(request=original, entry=b64encode(entry).decode(), bridge=b64encode(source).decode(),
                  entry_SHA256=bridge.pin(entry), bridge_SHA256=bridge.pin(source))
    result = bridge.envelope(out, original, packet, bridge.BRIDGE_ENTRY + source.decode(),
                             name="bridge", authority=8, result_seconds=45)
    return dict(probe=request, clean=clean, launch=result["remote_outcome"],
                bridge_request=original, requested_cards=intent["requested_cards"], reply=result["response"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publication")
    parser.add_argument("observation", type=Path)
    parser.add_argument("nodes", nargs="+")
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.publication, args.observation, args.nodes, probe_only=args.probe_only), sort_keys=True))


if __name__ == "__main__":
    main()
