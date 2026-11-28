"""Exact single-DCU admission and process-owned descriptor observations."""
from hashlib import sha256
import os
from pathlib import Path
import re
import stat
import time

PCI = re.compile(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")
RENDER = re.compile(r"renderD[0-9]+")
INDEX = re.compile(r"0|[1-9][0-9]{0,3}")
PARENT, NODE = "1103606", "f13r3n14"
FORBIDDEN = {"dbd7055c8ad247c0b0f59e95167be435", "a615b9f61be545e5bce03a9d5ac4470f",
             "1b22ddd9e5854853a43e646807e92b3f", "891b5c1ef19a4c40addcc7eb041564c2"}
ALIASES = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


def need(ok, code):
    if not ok:
        raise ValueError(code)


def request_ok(request):
    return bool(re.fullmatch("[0-9a-f]{32}", request)) and request not in FORBIDDEN


def exact_tres(value):
    parts = value.split(",")
    return len(parts) == 4 and any(
        set(parts) == {"cpu=8", "node=1", "gres/dcu=1", memory}
        for memory in ("mem=64000M", "mem=62.50G"))


def live_identity(row, env, cgroup, label):
    step = env.get("SLURM_STEP_ID", "")
    handle = PARENT + "." + step
    index = env.get("SLURM_STEP_GPUS", "")
    masks = {name: env[name] for name in ALIASES if name in env}
    need(step.isdecimal() and env.get("SLURM_JOB_ID") == PARENT
         and any({"job_" + PARENT, "step_" + step} <= set(line.split(":", 2)[-1].split("/"))
                 for line in cgroup.splitlines()), "EXACT_NUMERIC_CGROUP")
    tres = row.get("TRES", row.get("AllocTRES", ""))
    need(row["StepId"] == handle and row.get("Name", row.get("JobName")) == label and row["NodeList"] == NODE
         and row["State"] == "RUNNING" and exact_tres(tres), "EXACT_LIVE_ONE_DCU")
    need(INDEX.fullmatch(index) and env.get("SLURM_GPUS_ON_NODE") == "1"
         and "CUDA_VISIBLE_DEVICES" in masks and all(INDEX.fullmatch(v) for v in masks.values()),
         "UNMODIFIED_SINGLETON_SLURM_MASKS")
    return handle, index, masks, tres


def live_binding(row, env, cgroup, boot, scope, assigned, now):
    handle, index, masks, tres = live_identity(row, env, cgroup, scope["label"])
    need(assigned["request"] == scope["request"] and assigned["step"] == handle
         and assigned["node"] == NODE and assigned["boot_id"] == boot
         and assigned["index"] == index and assigned["kernel_device_rules_verified"] is True
         and assigned["configured_gres_binding_verified"] is True
         and re.fullmatch("[0-9a-f]{64}", assigned["independent_evidence_SHA256"])
         and PCI.fullmatch(assigned["pci"]) and RENDER.fullmatch(assigned["render"])
         and 0 <= now - assigned["observed_epoch"] <= 65, "INDEPENDENT_ASSIGNED_INDEX_PCI_MISSING")
    return dict(request=scope["request"], step=handle, node=NODE, boot_id=boot, CPU=8, memory_MiB=64000,
                GRES=1, zero_GRES=False, raw_controller_TRES=tres, actual_numeric_cgroup=True,
                scheduler_index=index, masks=masks, pci=assigned["pci"], render=assigned["render"],
                independent_evidence_SHA256=assigned["independent_evidence_SHA256"], verified_epoch=now)


def device_numbers(gate, drm=Path("/sys/class/drm"), dev=Path("/dev")):
    render = gate["render"]
    need(RENDER.fullmatch(render) and PCI.fullmatch(gate["pci"])
         and (drm / render / "device").resolve(strict=True).name == gate["pci"],
         "ASSIGNED_DRM_PCI")
    gpu = (dev / "dri" / render).lstat()
    kfd = (dev / "kfd").lstat()
    need(stat.S_ISCHR(gpu.st_mode) and stat.S_ISCHR(kfd.st_mode) and gpu.st_rdev != kfd.st_rdev
         and (drm / render / "dev").read_text().strip() == f"{os.major(gpu.st_rdev)}:{os.minor(gpu.st_rdev)}",
         "EXACT_CHARACTER_DEVICE_IDENTITY")
    return kfd.st_rdev, gpu.st_rdev


def fd_receipt(gate, numbers, *, initially=False, proc=Path("/proc/self"), syschar=Path("/sys/dev/char")):
    counts = dict(kfd=0, assigned_render=0, other=0)
    kfd, render = numbers
    for fd in (proc / "fd").iterdir():
        try:
            a = fd.stat()
            target = os.readlink(fd)
            marker = (proc / "fdinfo" / fd.name).read_text()
            b = fd.stat()
        except FileNotFoundError:
            continue
        if not stat.S_ISCHR(a.st_mode):
            counts["other"] += 1
            continue
        sysnode = syschar / f"{os.major(a.st_rdev)}:{os.minor(a.st_rdev)}"
        phys = str(sysnode.resolve())
        gpu_path = target == "/dev/kfd" or target.startswith("/dev/dri/") or "/drm/" in phys
        if not gpu_path and a.st_rdev not in numbers:
            counts["other"] += 1
            continue
        first = a.st_dev, a.st_ino, a.st_rdev, a.st_mode
        last = b.st_dev, b.st_ino, b.st_rdev, b.st_mode
        values = dict(line.split(":", 1) for line in marker.splitlines() if ":" in line)
        need(first == last and target == os.readlink(fd) and int(values["mnt_id"]) > 0
             and ("ino" not in values or int(values["ino"]) == a.st_ino), "UNSTABLE_DEVICE_DESCRIPTOR")
        if a.st_rdev == kfd and target == "/dev/kfd":
            counts["kfd"] += 1
        elif a.st_rdev == render and target == "/dev/dri/" + gate["render"]:
            counts["assigned_render"] += 1
        else:
            raise ValueError("UNASSIGNED_DRM_OR_DEVICE_ALIAS")
    need(not initially or counts["kfd"] == counts["assigned_render"] == 0, "DEVICE_OPEN_BEFORE_ADMISSION")
    return counts


def guest_gate(gate, env, boot, now):
    step = env.get("SLURM_STEP_ID", "")
    masks = {name: env[name] for name in ALIASES if name in env}
    need(request_ok(gate["request"]) and gate["actual_numeric_cgroup"] is True
         and gate["node"] == NODE and gate["step"] == PARENT + "." + step
         and gate["GRES"] == 1 and gate["zero_GRES"] is False and gate["boot_id"] == boot
         and exact_tres(gate["raw_controller_TRES"]) and masks == gate["masks"]
         and env.get("SLURM_STEP_GPUS") == gate["scheduler_index"] and env.get("SLURM_GPUS_ON_NODE") == "1"
         and 0 <= now - gate["verified_epoch"] <= 65, "EXACT_SAME_STEP_DEVICE_GATE")


def check_runtime_pci(gate, pci):
    need(pci == gate["pci"], "HIP_PCI_DIFFERS_FROM_INDEPENDENT_SLURM_BINDING")
