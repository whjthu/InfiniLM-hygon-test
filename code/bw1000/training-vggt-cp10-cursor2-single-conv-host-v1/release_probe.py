"""Verify the exact n01 physical roster and reduce a completed zero-GRES probe."""

import argparse
from contextlib import redirect_stdout
import errno
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import runpy
import socket
import sys


PARENT, NODE, UID = "1103606", "f13r1n01", 154459
PREDECESSOR = "1103606.6803"
OWNER_ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014/results/vggt-cp10-step11-n01-4883bbfb172f")
OWNER_MANIFEST = "f8377267a261d6fe5a5071aac4324f96a6e392395632a3e9e7e8bbf3281f09bc"
OWNER_HOST = "090d8f8559e0d92d747661512e097baf8633234eacc65939e0ab31cf56b64c78"
WORKER_EVIDENCE = "d5ab88631fa872ce4d5848dce2fafd4b06b1e7259a06fd8866343d1d5fad0cee"
PCI = ["0000:" + item + ":00.0" for item in ("09", "36", "55", "77", "85", "b5", "d5", "f5")]
UUID = re.compile(r"[a-f0-9]{32}")
BOOT = re.compile(r"[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def wire(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def load(path, expected=None):
    with path.open("rb") as stream:
        data = stream.read((64 << 10) + 1)
    require(0 < len(data) <= 64 << 10 and (expected is None or digest(data) == expected), "bounded proof input")
    return json.loads(data), digest(data)


def label(request):
    require(UUID.fullmatch(request), "exact diagnostic request")
    return "vggt-conv-release-n01-" + request[:12]


def read_topology(inventory):
    try:
        cards = inventory()
    except PermissionError as error:
        if error.errno not in (errno.EPERM, errno.EACCES):
            raise
        return dict(kfd_topology="DEFERRED_UNTIL_GPU_ASSIGNMENT", pci_to_kfd=None)
    require(sorted(cards) == PCI and len(set(cards.values())) == 8, "exact eight KFD topology entries")
    return dict(kfd_topology="VERIFIED", pci_to_kfd=cards)


def snapshot(request, port):
    require(UUID.fullmatch(request) and 20000 <= port <= 60999, "exact release probe request and port")
    require(os.getuid() == UID and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
            and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "(null)", "0"), "exact owned zero-GRES probe")
    host = OWNER_ROOT / "host.py"
    require(host.resolve(strict=True) == host and digest(host.read_bytes()) == OWNER_HOST, "exact original HOST")
    owner = runpy.run_path(str(host))
    owner["source"](OWNER_ROOT, OWNER_MANIFEST)
    old = owner["ancestor"](OWNER_ROOT, request)
    stdout = io.StringIO()
    with redirect_stdout(stdout):
        old.host_snapshot(OWNER_ROOT)
    data = json.loads(stdout.getvalue())
    import snapshot as host_snapshot

    topology = read_topology(host_snapshot.kfd_inventory)
    live = owner["remaining"](PREDECESSOR)
    require(data["pci"] == PCI and BOOT.fullmatch(data["boot_id"])
            and data["mode"] == "host_complete"
            and data["actual_host_numeric_cgroup"] is data["full_fd_inventory_performed"] is True
            and data["kfd_holder_count"] == 0 and not live, "exact n01 KFD, DRM and zero holders")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", port))
    data.update(request=request, predecessor=PREDECESSOR, parent=PARENT, port=port, port_clear=True,
                predecessor_processes_remaining=len(live),
                hyhal_present=Path("/opt/hyhal").is_dir(), **topology)
    return data


def reduce_release(request, worker_file, probe_file, accounting_file):
    label(request)
    worker, worker_sha = load(worker_file, WORKER_EVIDENCE)
    probe, probe_sha = load(probe_file)
    record, accounting_sha = load(accounting_file)
    row = record["row"]
    old = worker["response"]
    original = old["original_6803_accounting"]
    require(worker["rc"] == 0 and worker["remote_outcome"] == "RESPONSE_OBSERVED"
            and original[:4] == [PREDECESSOR, "training80-dcu-standby-afa1ba4fabd1-" + NODE, "COMPLETED", "0:0"]
            and old["original_worker"]["owned_worker_returned"] is True
            and old["original_worker"]["pci"] == PCI and old["later_n01_GPU_accounting"] == [],
            "exact original standby worker and terminal")
    topology = probe.get("kfd_topology", "VERIFIED")
    if topology == "VERIFIED":
        require(read_topology(lambda: probe["pci_to_kfd"])["kfd_topology"] == topology,
                "verified KFD topology receipt")
    else:
        require(topology == "DEFERRED_UNTIL_GPU_ASSIGNMENT" and probe.get("pci_to_kfd") is None,
                "expected a zero-GRES topology restriction")
    require(probe["request"] == request and probe["predecessor"] == PREDECESSOR
            and probe["parent"] == PARENT and probe["node"] == NODE and probe["pci"] == PCI
            and BOOT.fullmatch(probe["boot_id"]) and probe["mode"] == "host_complete"
            and probe["actual_host_numeric_cgroup"] is probe["full_fd_inventory_performed"] is probe["port_clear"] is True
            and probe["kfd_holder_count"] == probe["predecessor_processes_remaining"] == 0
            and probe["hyhal_present"] is True, "complete independent physical probe")
    require(len(row) == 9 and row[0] == probe["step"] and re.fullmatch(r"1103606\.\d+", row[0])
            and int(row[0].split(".")[1]) > 6803 and row[1:4] == [label(request), "COMPLETED", "0:0"]
            and row[5] == NODE and set(row[6].split(",")) in ({"cpu=2", "mem=2G", "node=1"},
                                                             {"cpu=2", "mem=2048M", "node=1"})
            and original[8] <= row[7] <= row[8], "exact independent zero-GRES accounting")
    provenance = dict(original_worker_SHA256=worker_sha, physical_probe_SHA256=probe_sha,
                      physical_accounting_SHA256=accounting_sha)
    return dict(request=request, parent=PARENT, node=NODE, row=original, pci=PCI, boot=probe["boot_id"],
                source_SHA256=digest(wire(provenance)), owned_worker_returned=True, independent_clean_post=True,
                kind="owned_standby_terminal", evidence=provenance, kfd_topology=topology)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    probe = sub.add_parser("probe")
    probe.add_argument("--request", required=True)
    probe.add_argument("--port", required=True, type=int)
    release = sub.add_parser("reduce")
    release.add_argument("--request", required=True)
    for name in ("worker-proof", "probe-proof", "probe-accounting", "out"):
        release.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "probe":
        print(wire(snapshot(args.request, args.port)).decode(), end="", flush=True)
        return
    result = reduce_release(args.request, args.worker_proof, args.probe_proof, args.probe_accounting)
    data = wire(result)
    with args.out.open("xb") as stream:
        stream.write(data)
    print(wire(dict(file=str(args.out), SHA256=digest(data))).decode(), end="")


if __name__ == "__main__":
    main()
