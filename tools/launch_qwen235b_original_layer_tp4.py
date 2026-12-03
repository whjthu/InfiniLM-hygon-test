"""Admit one owned, bounded native Qwen3-235B original-layer component."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from check_primus_dtk_provider import read_pinned
from launch_glm53_dsa_hip_backward import field_map, slurm


LABEL = "qwen235b-original-layer2-bf16-local-tp4ep4sp-v1"
RUNTIME = "incoming/qwen235b-megatron-local-rmsnorm-sp-v1"
RUNTIME_RECEIPT = "d9b1bd813a2d3b8a9903d78855fdc47c5edb74c3e4630476a94caad21963b356"
RUNTIME_QUALIFICATION = "a513994cf429c2f5602e1f8c35d25b9c794128ff962dd91fa54beb6c3731bb2d"
WEIGHTS = Path("/public/home/aclsylqidf/shared/Qwen3-235B-A22B-Instruct-2507")
CARDS, MEMORY, MINUTES = 4, 65536, 12


def store(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def boot_identity():
    return sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest()


def physical(port, node):
    import socket

    cards = {}
    for device in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        if not re.fullmatch(r"card\d+", device.name):
            continue
        pci = (device / "device").resolve(strict=True)
        capacity = pci / "mem_info_vram_total"
        if capacity.is_file() and int(capacity.read_text()) == 68702699520:
            if pci.name in cards:
                raise ValueError("Duplicate physical card PCI address")
            cards[pci.name] = {"total": int(capacity.read_text()), "used": int((pci / "mem_info_vram_used").read_text())}
    if socket.gethostname().split(".")[0] != node or len(cards) != 8:
        raise ValueError("Expected the selected node's eight physical Hygon cards")
    kfd = Path("/sys/class/kfd/kfd/proc")
    if any(p.name.isdecimal() for p in kfd.iterdir()):
        raise ValueError("The local device process table is not empty")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", port))
    available = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:"))) // 1024
    if available < MEMORY or any(v["total"] - v["used"] < 16 << 30 for v in cards.values()):
        raise ValueError("Insufficient physical memory headroom")
    print(json.dumps({"node": node, "cards": cards, "host_mem_available_mib": available,
                      "port": port, "parent": os.environ["SLURM_JOB_ID"], "step": os.environ["SLURM_STEP_ID"],
                      "kfd_device_processes": 0}, sort_keys=True))


def current_slot(parent, node):
    alloc = field_map(slurm("scontrol", "show", "job", "-o", parent)[0])
    if alloc["JobState"] != "RUNNING" or not alloc["UserId"].endswith(f"({os.getuid()})"):
        raise ValueError("The launching user does not own the active parent allocation")
    if node not in slurm("scontrol", "show", "hostnames", alloc["NodeList"]):
        raise ValueError("The selected worker is outside the owned allocation")
    if not re.fullmatch(r"\d+M", alloc["MinMemoryNode"]) or int(alloc["MinMemoryNode"][:-1]) < MEMORY:
        raise ValueError("The parent cannot grant the declared per-node memory")
    node_info = field_map(slurm("scontrol", "show", "node", "-o", node)[0])
    if node_info["State"] not in {"MIXED", "ALLOCATED"} or "dcu:Hygon:8" not in node_info["Gres"]:
        raise ValueError("The physical node does not match the approved Hygon layout")
    prior = slurm("sacct", "-j", parent, "-n", "-P", "--format=JobID,JobName%128,State")
    if any(row.split("|")[1] == LABEL for row in prior if row.count("|") >= 2):
        raise ValueError("The exact new component scope already has an original step")
    for row in map(field_map, slurm("scontrol", "show", "step", parent, "-o")):
        if row.get("Name") == LABEL:
            raise ValueError("The exact component scope is in flight")
        if row.get("State") in {"RUNNING", "CONFIGURING", "COMPLETING", "PENDING"} and "gres/" in row.get("TRES", ""):
            nodes = row.get("NodeList") or row.get("Nodes")
            if nodes and node in slurm("scontrol", "show", "hostnames", nodes):
                raise ValueError("The selected node already carries an accelerator step")


def verify_sources(project, package, claim):
    for name, expected in claim["staged_sources"].items():
        if Path(name).name != name:
            raise ValueError("Source manifest must identify exact staged leaf files")
        read_pinned(package / name, expected)
    base = project / RUNTIME
    q = json.loads(read_pinned(base / "qualification-receipt.json", RUNTIME_QUALIFICATION))
    if q["rc"] != 0 or {r["slurm_step"] for r in q["ranks"]} != {"1194900.4481"}:
        raise ValueError("Missing the exact real patched RMSNorm CPU qualification")
    completed = slurm("sacct", "-j", "1194900.4481", "--duplicates", "-n", "-P", "-o", "JobIDRaw,State,ExitCode")
    if [line for line in completed if line.startswith("1194900.4481|")] != ["1194900.4481|COMPLETED|0:0"]:
        raise ValueError("The actual RMSNorm CPU step did not reach its accepted terminal")
    provider = base / "provider"
    installed = json.loads(read_pinned(provider / "rmsnorm-provider-install-receipt.json", RUNTIME_RECEIPT))
    for name, expected in installed["source_tree"].items():
        src = (provider / name).resolve(strict=True)
        if not src.is_relative_to(provider):
            raise ValueError("A runtime source dependency escapes the original pinned provider")
        read_pinned(src, expected)
    return provider


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--claim", type=Path)
    parser.add_argument("--claim-sha256")
    parser.add_argument("--node", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--placement", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--physical", action="store_true", help="Read physical state inside the declared zero-GRES placement step")
    mode.add_argument("--capture-placement", action="store_true")
    mode.add_argument("--execute", action="store_true")
    opts = parser.parse_args()
    if not re.fullmatch(r"f\d+r\d+n\d+", opts.node) or not 1024 <= opts.port <= 65535:
        raise ValueError("Provide one exact owned node and local rendezvous port")
    if opts.physical:
        physical(opts.port, opts.node)
        return
    claim = json.loads(read_pinned(opts.claim, opts.claim_sha256))
    project = Path(claim["project"]).resolve(strict=True)
    package = opts.claim.resolve(strict=True).parent
    parent = claim["resources"]["parent"]
    if (claim["scope"] != LABEL or package != project / "incoming" / LABEL
            or claim["resources"] != {"parent": parent, "gpu": CARDS, "memory_mib": MEMORY, "wall_minutes": MINUTES}
            or opts.node != claim["node"] or opts.port != claim["port"] or parent != "1194900"):
        raise ValueError("Use the exact new single-layer scope and resource claim")
    for hold_file, pin in claim["hold_files"].items():
        hold = json.loads(read_pinned(package / hold_file, pin))
        if hold["state"] != "RELEASED_BY_USER" and opts.node in hold["nodes"]:
            raise ValueError("The node is held by the user or InfiniOps")
    current_slot(parent, opts.node)
    if opts.capture_placement:
        if opts.placement is None or not opts.placement.resolve().is_relative_to(project / "results"):
            raise ValueError("Preserve the exact node proof in shared results")
        node_data = subprocess.check_output(["srun", "--threads=1", f"--jobid={parent}", "--nodes=1", "--ntasks=1",
                                            "--exact", "--gres=none", "--mem=128M", "--time=1", "--immediate=8",
                                            f"--job-name={LABEL}-placement", f"--nodelist={opts.node}", sys.executable,
                                            "-B", __file__, "--physical", "--node", opts.node, "--port", str(opts.port)],
                                           text=True, timeout=38)
        proof = {"claim_sha256": opts.claim_sha256, "boot": boot_identity(), "monotonic": time.monotonic(),
                 "observed": json.loads(node_data)}
        store(opts.placement, proof)
        print(json.dumps({"path": str(opts.placement), "sha256": sha256(opts.placement.read_bytes()).hexdigest(),
                          "node": opts.node, "physical_cards": len(proof["observed"]["cards"])}))
        return

    provider = verify_sources(project, package, claim)
    out = project / "results" / LABEL
    if out.exists():
        raise ValueError("The prior exact invocation has durable state and must be reconciled")
    app = Path("/public/software/apps/apptainer/1.3.4/bin/apptainer")
    sandbox = project / "containers/dtk26-sandbox-r1"
    if not (app.is_file() and sandbox.is_dir()):
        raise ValueError("The previously qualified DTK container is missing")
    pythonpath = os.pathsep.join(map(str, [provider,
        project / "results/training-minicpm-hygon-processor-r2/cpu/runtime-site",
        project / "results/training-vlm-swift-offline-runtime-v1/site",
        project / "results/training-qwen-a68952c-swift-initial-CPU-v1/framework"]))
    worker = package / "check_qwen235b_native_original_layer_tp4.py"
    cmd = ["srun", "--threads=1", "--verbose", f"--jobid={parent}", "--nodes=1", "--ntasks=1", "--exact",
           f"--gres=dcu:{CARDS}", f"--mem={MEMORY}M", f"--time={MINUTES}", "--immediate=8", "--kill-on-bad-exit=1",
           f"--nodelist={opts.node}", f"--job-name={LABEL}", str(app), "exec", "--no-home", "--pwd", "/", "--bind",
           f"{project}:{project}:ro,{out}:{out}:rw,{WEIGHTS}:{WEIGHTS}:ro,/opt/hyhal:/opt/hyhal:ro", str(sandbox),
           "/bin/bash", "-c", 'set -e; source /opt/dtk/env.sh; exec "$@"', LABEL, "env", "PYTHONNOUSERSITE=1",
           "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "CUDA_DEVICE_MAX_CONNECTIONS=1", "HF_HUB_OFFLINE=1",
           "TRANSFORMERS_OFFLINE=1", f"PYTHONPATH={pythonpath}", f"HOME={out}", "python3", "-B", "-m",
           "torch.distributed.run", "--nnodes=1", "--nproc_per_node=4", "--master-addr=127.0.0.1",
           f"--master-port={opts.port}", "--rdzv-conf=timeout=90", "--max_restarts=0", str(worker),
           "--checkpoint", str(WEIGHTS), "--rank-output", str(out / "ranks")]
    if not opts.execute:
        print(json.dumps({"mode": "dry", "argv": cmd, "scope": LABEL, "gpu_count": CARDS,
                          "placement_required_for_execute": True}))
        return

    recorded = json.loads(opts.placement.read_bytes())
    observed = recorded["observed"]
    step = int(observed["step"])
    prior_cpu = slurm("sacct", "--duplicates", "-n", "-P", "-j", f"{parent}.{step}",
                     "-o", "JobIDRaw,JobName%128,State,ExitCode,AllocTRES%100")
    actual = [r.split("|") for r in prior_cpu if r.startswith(f"{parent}.{step}|")]
    if (recorded["claim_sha256"] != opts.claim_sha256 or recorded["boot"] != boot_identity()
            or not 0 <= time.monotonic() - recorded["monotonic"] <= 180 or observed["node"] != opts.node
            or observed["parent"] != parent or observed["port"] != opts.port or len(actual) != 1
            or actual[0][1:4] != [LABEL + "-placement", "COMPLETED", "0:0"] or "gres/" in actual[0][4]):
        raise ValueError("Require the current boot's fresh successful zero-card physical evidence")
    out.mkdir(mode=0o700)
    (out / "ranks").mkdir(mode=0o700)
    store(out / "intent.json", {"scope": LABEL, "argv": cmd, "claim_sha256": opts.claim_sha256,
                                "physical_receipt_sha256": sha256(opts.placement.read_bytes()).hexdigest(),
                                "utc": datetime.now(timezone.utc).isoformat()})
    with (out / "stdout").open("xb") as stdout, (out / "stderr").open("xb") as stderr:
        owned = subprocess.Popen(cmd, stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL, start_new_session=True)
    store(out / "owned-launcher.json", {"pid": owned.pid, "worker": opts.node})
    print(json.dumps({"scope": LABEL, "submission": "NATIVE_STEP_REQUIRES_ACCOUNTING", "owned_launcher_pid": owned.pid}))


if __name__ == "__main__":
    main()
