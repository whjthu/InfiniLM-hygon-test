"""Bind an already authorized live singleton, then run the frozen DTK container."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import time

from device import NODE, PARENT, exact_tres, live_binding, live_identity, need, request_ok
from original_host import (CPU, MEM_LIMIT_MIB, ROOT, TERMINAL, accounting, container, query, read,
                           save, fields, digest)

HERE = Path(__file__).resolve().parent
LABEL = "t09-abo-4560-single-dcu-reload-v1"


def stage_files(manifest_sha):
    raw = read(HERE / "SOURCE.json", 65536, manifest_sha)
    files = json.loads(raw)["files"]
    need(set(files) == {"worker.py", "original_host.py", "device.py", "compute.py", "runtime_pci.py",
                       "assigned_kfd.py"}, "EXACT_RENDERED_WORKER_CLOSURE")
    for name, pin in files.items():
        need(len(read(HERE / name, pin["bytes"], pin["SHA256"])) == pin["bytes"], "EXACT_RENDERED_MEMBER")
    return digest(raw)


def only_step(handle):
    result = [v for v in map(fields, query("scontrol", "show", "step", handle, "--oneliner"))
              if v.get("StepId") == handle]
    need(len(result) == 1, "EXACT_ONE_CONTROLLER_STEP")
    return result[0]


def argv(here, request, gate):
    result = container(here, request, gate)
    replace = "export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1; "
    need(result[-1].count(replace) == 1, "EXACT_ORIGINAL_CONTAINER_MASK_ANCHOR")
    result[-1] = result[-1].replace(replace, "")
    return result


def run(args):
    need(request_ok(args.request), "NEW_REQUEST_ONLY")
    here = ROOT / "incoming" / (LABEL + "-" + args.request)
    need(HERE == here / "src" and socket.gethostname().split(".")[0] == NODE, "EXACT_NAMESPACE_AND_HOST")
    manifest = stage_files(args.manifest)
    intent = json.loads(read(here / "GPU_INTENT.json", 8192, args.intent_sha))
    now = time.time()
    label = LABEL + "-" + args.request[:12]
    need(intent["request"] == args.request and intent["label"] == label
         and intent["manifest_SHA256"] == manifest and intent["root_GPU_GO"] is True
         and intent["resources"] == {"CPU": CPU, "memory_MiB": MEM_LIMIT_MIB, "DCU": 1}
         and 0 <= now - intent["issued_epoch"] <= 65, "EXACT_FRESH_ROOT_SCOPE")
    need(not any(os.environ.get(name) for name in ("APPTAINER_BIND", "APPTAINER_BINDPATH",
             "SINGULARITY_BIND", "SINGULARITY_BINDPATH", "LD_PRELOAD", "LD_AUDIT", "LD_PROFILE"))
         and not any(key.startswith(("APPTAINERENV_", "SINGULARITYENV_")) for key in os.environ),
         "UNEXPECTED_LOADER_OR_CONTAINER_INJECTION")
    step = os.environ.get("SLURM_STEP_ID", "")
    need(step.isdecimal() and os.environ.get("SLURM_JOB_ID") == PARENT, "EXACT_NUMBERED_STEP")
    handle = PARENT + "." + step
    cgroup = Path("/proc/self/cgroup").read_text()
    live_identity(only_step(handle), os.environ, cgroup, label)
    save(here / "awaiting-assignment.json", {"request": args.request, "step": handle, "node": NODE,
                                           "intent_SHA256": args.intent_sha,
                                           "slurm_index": os.environ.get("SLURM_STEP_GPUS")})
    pin_file = here / "ASSIGNMENT.SHA256"
    until = min(time.time() + 35, intent["issued_epoch"] + 65)
    while not pin_file.exists() and time.time() < until:
        time.sleep(0.25)
    assignment_sha = read(pin_file, 65).decode("ascii").strip()
    need(re.fullmatch("[0-9a-f]{64}", assignment_sha) and time.time() < until, "EXACT_ASSIGNMENT_PIN_AND_DEADLINE")
    raw = read(here / "ASSIGNMENT.json", 8192, assignment_sha)
    proof = json.loads(raw)
    evidence_raw = read(here / "ASSIGNMENT-EVIDENCE.json", 32768, proof["independent_evidence_SHA256"])
    evidence = json.loads(evidence_raw)
    need(all(evidence[name] == proof[name] for name in ("request", "step", "node", "boot_id", "index", "pci", "render"))
         and evidence["allowed_GPU_PCIs"] == [proof["pci"]]
         and evidence["effective_kernel_rule_verified"] is True
         and evidence["configured_scheduler_mapping_verified"] is True, "INDEPENDENT_PHYSICAL_MAPPING_EVIDENCE")
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    gate = live_binding(only_step(handle), os.environ, cgroup, boot,
                        {"label": label, "request": args.request}, proof, time.time())
    need(intent["preflight_SHA256"] == proof["same_boot_clean_preflight_SHA256"]
         and proof["intent_SHA256"] == args.intent_sha
         and re.fullmatch("[0-9a-f]{64}", intent["preflight_SHA256"]), "EXACT_PREFLIGHT_CHAIN")
    gate.update(assignment_SHA256=digest(raw), manifest_SHA256=manifest, intent_SHA256=args.intent_sha)
    pin = save(here / "compute-gate.json", gate)
    os.chdir("/")
    command = argv(here, args.request, pin["SHA256"])
    os.execv(command[0], command)


def reconcile(args):
    need(request_ok(args.request), "NEW_REQUEST_ONLY")
    here = ROOT / "incoming" / (LABEL + "-" + args.request)
    label = LABEL + "-" + args.request[:12]
    need(HERE == here / "src", "EXACT_TERMINAL_NAMESPACE")
    stage_files(args.manifest)
    matches = [row for row in accounting(PARENT) if row[1] == label]
    need(len(matches) <= 1, "DUPLICATE_ORIGINAL_RELOAD_STEP")
    out = {"request": args.request, "qualified": False, "GPU_forward": 0, "blind_GO": False,
           "planned_adapter_tensors": 216, "rows": matches}
    if not matches or matches[0][2] not in TERMINAL:
        print(json.dumps(out, sort_keys=True))
        return
    row = matches[0]
    need(re.fullmatch(PARENT + r"\.\d+", row[0]) and exact_tres(row[6])
         and row[5] == NODE and row[4].isdigit() and int(row[4]) <= 480
         and row[7] <= row[8] and row[8] not in {"", "Unknown"}, "EXACT_TERMINAL_SINGLE_DCU")
    out["terminal"] = True
    if row[2:4] == ["COMPLETED", "0:0"]:
        gate_raw = read(here / "compute-gate.json", 8192)
        gate = json.loads(gate_raw)
        raw = read(here / "result.json", 32768)
        result = json.loads(raw)
        post_raw = read(here / "independent-post.json", 8192, args.post_sha)
        post = json.loads(post_raw)
        post_rows = [r for r in accounting(post["step"]) if r[0] == post["step"]]
        need(len(post_rows) == 1 and post_rows[0][1:4] == [label + "-post", "COMPLETED", "0:0"]
             and post_rows[0][5:7] == [NODE, "cpu=1,mem=1G,node=1"]
             and post_rows[0][7] >= row[8], "EXACT_INDEPENDENT_ZERO_GRES_POST")
        need(gate["request"] == result["request"] == post["request"] == args.request
             and gate["step"] == result["actual_step"] == post["worker_step"] == row[0]
             and gate["boot_id"] == post["boot_id"] and gate["pci"] in post["pci"]
             and len(set(post["pci"])) == 8 and post["kfd_holder_count"] == 0
             and post["full_fd_inventory_performed"] is True
             and result["allocation_receipt_SHA256"] == digest(gate_raw)
             and result["assigned_GPU"]["pci"] == gate["pci"]
             and result["passed"] is True and result["actual_GPU"] == 1
             and result["actual_forward"] == result["actual_optimizer_updates"] == 0
             and result["adapter"]["copied_and_compared"] == 216,
             "MODEL_DEVICE_OR_INDEPENDENT_PHYSICAL_RETURN_MISMATCH")
        out.update(qualified=True, worker_SHA256=digest(raw), independent_post_SHA256=digest(post_raw),
                   post_accounting=post_rows[0])
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("compute", "read-terminal"))
    for word in ("request", "manifest"):
        parser.add_argument("--" + word, required=True)
    parser.add_argument("--intent-sha")
    parser.add_argument("--post-sha")
    options = parser.parse_args()
    if options.phase == "compute":
        need(bool(re.fullmatch("[0-9a-f]{64}", options.intent_sha or "")), "EXACT_INTENT_SHA")
        run(options)
    else:
        need(bool(re.fullmatch("[0-9a-f]{64}", options.post_sha or "")), "EXACT_POST_SHA")
        reconcile(options)
