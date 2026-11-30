"""Verify the selected HIP PCI in the actual VGGT numbered GPU step."""
import ctypes
import json
import os
from pathlib import Path
import re
import socket
import sys
import time


sys.path.insert(0, "/ancestor")
import snapshot
from assigned_kfd import assigned_kfd


def need(ok, code):
    if not ok:
        raise ValueError(code)


def main():
    from hashlib import sha256
    path = Path("/pre/before.json")
    raw = path.read_bytes()
    need(os.statvfs(path).f_flag & os.ST_RDONLY and len(raw) <= 16384
         and sha256(raw).hexdigest() == sys.argv[1], "EXACT_RO_N01_PRE")
    before = json.loads(raw)
    job, number = (os.environ.get(key, "") for key in ("SLURM_JOB_ID", "SLURM_STEP_ID"))
    step = job + "." + number
    need(job == "1103606" and number.isdecimal() and socket.gethostname().split(".")[0] == before["node"] == "f13r1n01"
         and step != before["step"] and os.environ.get("SLURM_STEP_GPUS", "").isdecimal()
         and re.search(rf"/job_{job}(?:\.scope)?/step_{number}(?:\.scope)?(?:/|$)",
                       Path("/proc/self/cgroup").read_text(), re.MULTILINE), "EXACT_N01_ACTIVE_ONE_CARD_STEP")
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    roster = snapshot.drm_inventory()
    need(boot == before["boot_id"] and roster == before["pci"] and not snapshot.kernel_holders()
         and 0 <= time.monotonic_ns() - before["monotonic_ns"] <= 45_000_000_000, "EXACT_CURRENT_PRE_AND_PHYSICAL_ROSTER")
    hip = ctypes.CDLL("libamdhip64.so")
    count = ctypes.c_int()
    buf = ctypes.create_string_buffer(32)
    need(hip.hipGetDeviceCount(ctypes.byref(count)) == 0 and count.value == 1
         and hip.hipDeviceGetPCIBusId(buf, len(buf), 0) == 0, "EXACT_ONE_ASSIGNED_HIP")
    name = buf.value.decode().lower()
    pci = "0000:" + name if len(name) == 7 else name
    need(pci in roster, "EXACT_ASSIGNED_PCI_ON_N01")
    print("VGGT_N01_ASSIGNMENT " + json.dumps(dict(step=step, boot=boot, roster=roster, pci=pci,
          kfd=assigned_kfd(pci))), flush=True)


if __name__ == "__main__":
    main()
