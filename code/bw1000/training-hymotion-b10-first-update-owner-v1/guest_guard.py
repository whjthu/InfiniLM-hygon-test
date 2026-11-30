"""Verify the admitted single visible device, then exec the original B10 worker."""
import ctypes
import os
from pathlib import Path
import re
import sys
import time

import owner


def readonly(path):
    owner.need(path.resolve(strict=True) == path and os.statvfs(path).f_flag & os.ST_RDONLY,
               "EXACT_EFFECTIVE_READONLY_GPU_BIND")


def one_hip(pci):
    lib = ctypes.CDLL("libamdhip64.so")
    count = ctypes.c_int()
    owner.need(lib.hipGetDeviceCount(ctypes.byref(count)) == 0 and count.value == 1,
               "EXACT_SINGLE_EFFECTIVE_HIP_DEVICE")
    bdf = ctypes.create_string_buffer(32)
    owner.need(lib.hipDeviceGetPCIBusId(bdf, len(bdf), 0) == 0, "EXACT_NATIVE_VISIBLE_HIP_PCI")
    value = bdf.value.decode().lower()
    value = "0000:" + value if len(value) == 7 else value
    owner.need(owner.PCI.fullmatch(value) and value in pci, "EXACT_VISIBLE_HIP_DEVICE_IN_PHYSICAL_ADMISSION")
    return value


def main(grant_sha, pre_sha):
    paths = [Path(name) for name in ("/owner-code", "/authority", "/bundle", "/hymotion-src", "/qualified",
                                    "/project-dependencies", "/data", "/weights", "/qwen", "/clip",
                                    "/training-runtime", "/opt/hyhal")]
    for path in paths:
        readonly(path)
    for path in (Path("/output"), Path("/tmp")):
        owner.need(path.resolve(strict=True) == path and not os.statvfs(path).f_flag & os.ST_RDONLY,
                   "EXACT_PRIVATE_WRITABLE_OUTPUT_AND_SCRATCH")
    authority = Path("/authority")
    auth = owner.doc(authority / "grant.json", grant_sha, private=True)
    pre = owner.doc(authority / "pre.json", pre_sha, private=True)
    intent = owner.doc(authority / "gpu-intent.json", private=True)
    marker = owner.doc(Path("/tmp/.owner.json"), private=True)
    step = os.environ.get("SLURM_JOB_ID", "") + "." + os.environ.get("SLURM_STEP_ID", "")
    assignment = os.environ.get("SLURM_STEP_GPUS", "")
    owner.need(owner.STEP.fullmatch(step) and assignment.isdecimal() and os.environ.get("SLURM_GPUS_ON_NODE") == "1"
               and step != pre["step"] and step == marker["step"] and marker["request"] == pre["request"] == auth["request"]
               and intent == dict(authority_SHA256=grant_sha, pre_SHA256=pre_sha, request=auth["request"], role="gpu")
               and auth["boot"] == pre["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
               and auth["pci"] == pre["pci"] and auth["epoch"] <= time.time() < auth["deadline"]
               and 0 <= time.monotonic_ns() - pre["monotonic_ns"] <= 65_000_000_000,
               "EXACT_FRESH_BOUND_GUEST_AUTHORITY")
    for variable in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        if variable in os.environ:
            owner.need(re.fullmatch(r"(?:[0-9]+|GPU-[0-9a-fA-F-]+)", os.environ[variable]),
                       "NO_WIDENED_OR_EMPTY_VISIBLE_DEVICE_MASK")
    path = Path("/bundle/worker.py")
    owner.read(path, owner.WORKER, 5883)
    owner.read(Path("/bundle/sealed_pipeline.py"), owner.SEALED, 2642)
    assigned_pci = one_hip(pre["pci"])
    owner.put(Path("/output/device.json"), dict(request=auth["request"], step=step, assigned_Slurm_ordinal=int(assignment),
                                               assigned_PCI=assigned_pci, physical_PCI=pre["pci"], visible_device_count=1))
    argv = [sys.executable, "-B", "-u", str(path), "--framework", "/qualified/framework/generation/src",
            "--source", "/hymotion-src", "--weights", "/weights", "--qwen", "/qwen", "--clip", "/clip",
            "--input-manifest", "/data/training-data-manifest.json", "--output", "/output/train"]
    os.execv(sys.executable, argv)


if __name__ == "__main__":
    main(*sys.argv[1:])
