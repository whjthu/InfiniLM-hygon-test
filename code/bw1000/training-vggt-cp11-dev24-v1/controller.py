"""Run one bounded Dev24 comparison on f13r1n09 using the verified VGGT owner."""

from argparse import ArgumentParser
from contextlib import ExitStack, redirect_stdout
import fcntl
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import runpy
import socket
import stat
import subprocess
import sys
import time


R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014/results")
TRAIN = R / "vggt-cp10-step11-n01-60a3d796d7e3"
CHECKPOINTS = TRAIN / "output/vggt-cp10-step11-60a3d796d7e34b709c2f662a8d26d2c2"
DEV = R / "training-vggt-tum-cross-camera-dev24-v1-staged/inputs"
ORIGINAL_MANIFEST = "4d8ebf5a6e4d05884103728eb56ae8d63b1b0e8720af644f1acfa7c3e905bb08"
HOST_SHA = "90806236f52deb7d3868232bb872709c103878d61d5e683c24d3c792ec8f178c"
PACKAGE_SHA = "eba17893bbfc946286cea6ab5417fd5375073987202d0c90fbd633333da29beb"
INPUT_SHA = "3e6401b9b3adc9d6516f8c75c33b827bcf71dcf0e20ccc258f75e8235b2affa6"
PROOF_SHA = "c88341606d2f2b5ff25ec8a68cf7ca7248bda5b57d48d3d4a7becca6b415d68f"
PARENT, NODE, UID = "1103606", "f13r1n09", 154459
HERE = Path(__file__).resolve().parent


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def original(request):
    entry = TRAIN / "host.py"
    need(digest(entry) == HOST_SHA, "Original VGGT owner changed")
    owner = runpy.run_path(str(entry))
    context = owner["ancestor"].__globals__
    context.update(NODE=NODE, label=lambda key, phase=None:
                   "vggt-cp11-dev24-" + key[:12] + ("-" + phase if phase else ""))
    owner["source"](TRAIN, ORIGINAL_MANIFEST)
    helper = owner["ancestor"](TRAIN, request)
    return owner, helper


def check_package():
    manifest = HERE / "score_source/SOURCE_FILES.json"
    need(digest(manifest) == PACKAGE_SHA, "Exact Dev24 scorer manifest required")
    for name, pin in json.loads(manifest.read_bytes()).items():
        need(digest(manifest.parent / name) == pin, "Exact scorer source changed: " + name)
    need(digest(DEV / "inputs-private.json") == INPUT_SHA, "Original Dev24 manifest changed")
    need(all((CHECKPOINTS / arm / "train/checkpoint-11.pt").stat().st_size == 2594191443
             for arm in ("native", "half")), "Original CP11 extent changed")


def phase_snapshot(old, root, intent):
    capture = io.StringIO()
    with redirect_stdout(capture):
        old.host_snapshot(root)
    value = json.loads(capture.getvalue())
    need(value["node"] == NODE and len(value["pci"]) == len(set(value["pci"])) == 8
         and value["kfd_holder_count"] == 0 and value["full_fd_inventory_performed"],
         "Expected complete pre/post physical cleanup")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", intent["port"]))
    value.update(request=intent["request"], port_clear=True)
    return value


def compute(owner, old, root, request, role):
    intent = owner["doc"](root / "intent.json")
    need(intent["request"] == request and time.time() < intent["valid_through_epoch"], "Expired phase")
    step = owner["active_step"](old, request, role)
    if role == "pre":
        owner["put"](root / "pre-input/before.json", phase_snapshot(old, root, intent))
        return
    pre = root / "pre-input/before.json"
    before = owner["doc"](pre)
    if role == "post":
        value = phase_snapshot(old, root, intent)
        gpu = owner["doc"](root / "gpu-row.json")
        need(value["boot_id"] == before["boot_id"] and value["pci"] == before["pci"]
             and not owner["remaining"](gpu[0]), "GPU owner or boot identity changed")
        value.update(GPU_step=gpu[0])
        owner["put"](root / "after.json", value)
        return
    probe = owner["container"](TRAIN, ["/dev24-assigned.py", digest(pre)],
                extra=((root / "pre-input", "/pre", "ro"), (root / "assigned.py", "/dev24-assigned.py", "ro")))
    invocation = subprocess.run(probe, stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=20)
    prefix = b"VGGT_N01_ASSIGNMENT "
    lines = [line[len(prefix):] for line in invocation.stdout.splitlines() if line.startswith(prefix)]
    raw, = lines
    assigned = json.loads(raw)
    need(assigned["step"] == step and assigned["roster"] == before["pci"]
         and assigned["boot"] == before["boot_id"], "GPU assignment does not match pre witness")
    owner["put"](root / "device.json", assigned)
    out = root / "output"
    (out / "miopen-diagnostic-home").mkdir(mode=0o700)
    argv = owner["container"](TRAIN, ["/score/tools/score_vggt_tum_cross_camera_dev.py",
        "--inputs", "/dev24/inputs-private.json", "--inputs-sha", INPUT_SHA,
        "--head-authority", "/score/proof/cp11.json", "--head-authority-sha", PROOF_SHA,
        "--native", "/cp11/native/train/checkpoint-11.pt", "--half", "/cp11/half/train/checkpoint-11.pt",
        "--upstream", "/vggt-source", "--weights", "/weights/model.pt", "--output", "/output/score"],
        extra=((HERE / "score_source", "/score", "ro"), (DEV, "/dev24", "ro"),
               (CHECKPOINTS, "/cp11", "ro"), (out, "/output", "rw"),
               (old.UPSTREAM, "/vggt-source", "ro"), (old.WEIGHTS, "/weights", "ro")),
        diagnostic_home=True)
    owner["group_work"](argv, root, min(time.time() + 1120, intent["valid_through_epoch"] - 90))


def lock(stack):
    path = R / ".training80-dcu-standby.lock"
    stream = stack.enter_context(os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), "rb"))
    member = os.fstat(stream.fileno())
    need(stat.S_ISREG(member.st_mode) and member.st_uid == UID and member.st_ino == path.lstat().st_ino,
         "Expected project admission lock inode")
    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


def start(owner, old, root, request):
    need(not os.environ.get("SLURM_STEP_ID"), "Expected project login owner")
    now = time.time()
    intent = dict(request=request, node=NODE, parent=PARENT, epoch=now,
                  valid_through_epoch=now + 1500, port=43089, planned_windows=24, planned_predictions=66)
    deadline = intent["valid_through_epoch"]
    stages = {}

    def submit(role, unlock=None):
        command = [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()), request, role]
        return old.step(root, role, command, deadline, unlock)

    with ExitStack() as stack:
        lock(stack)
        old.dual_clear(intent)
        owner["put"](root / "intent.json", intent)
        stages["pre"] = submit("pre")
        need(stages["pre"]["passed"], "Pre snapshot failed")
        old.dual_clear(intent)
        stages["gpu"] = submit("gpu", stack.close)
    handle = stages["gpu"].get("row")
    if stages["gpu"]["terminal_visible"] and handle:
        with ExitStack() as stack:
            lock(stack)
            old.dual_clear(intent)
            owner["put"](root / "gpu-row.json", handle)
            stages["post"] = submit("post")
    owner["put"](root / "outcome.json", dict(request=request, stages=stages, planned=66, no_replay=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("request")
    parser.add_argument("role", choices=("start", "pre", "gpu", "post"))
    args = parser.parse_args()
    need(os.getuid() == UID and re.fullmatch("[a-f0-9]{32}", args.request)
         and HERE.name == "vggt-cp11-dev24-" + args.request[:12], "Exact owner and request directory required")
    check_package()
    api, worker = original(args.request)
    if args.role == "start":
        start(api, worker, HERE, args.request)
    else:
        compute(api, worker, HERE, args.request, args.role)
