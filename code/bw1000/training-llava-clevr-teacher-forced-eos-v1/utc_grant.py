"""Normalize the unclaimed LLaVA grant to the controller's actual UTC accounting."""

from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time
from types import ModuleType


REQUEST = "6da514c15e7a42aa9b03bbd0a8215c39"
ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
STAGE = ROOT / f"incoming/llava-clevr-teacher-forced-eos-v1-{REQUEST[:12]}-stage"
EVIDENCE = ROOT / "results" / ("llava-eos-rank-n14-release-" + REQUEST)
FAILED_LOG = "73ba89e71612a3e283ea1a289339006849ff731dc58e2ea7b41da0540461661e"
HOST_SHA = "14ffc486bf3b48f241499c0e2d3f746431d74347f0782fafa940392a773515d8"
GUARD_SHA = "0cac314f5f38d159d37c4e51b46628afccf975c7c5c75c6e0b18dd62bc8fd02b"
PHYSICAL_SHA = "f9f3d2ecf815eda992c1a0e6d62ab49ce86f3a6b3d6036235ffde7f00265d376"


def load(path, pin, name):
    content = path.read_bytes()
    if path.resolve(strict=True) != path or sha256(content).hexdigest() != pin:
        raise ValueError("exact prior source required")
    mod = ModuleType(name)
    mod.__file__ = str(path)
    exec(compile(content, mod.__file__, "exec"), vars(mod))
    return mod


def launch():
    if os.geteuid() != 154459:
        raise ValueError("exact project UID required")
    os.environ.update(TZ="UTC", SLURM_TIME_FORMAT="standard")
    owner = load(STAGE / "host.py", HOST_SHA, "rank_native_owner")
    guard = load(STAGE / "standby_guard.py", GUARD_SHA, "rank_guard")
    target, _, _ = owner.staged(REQUEST)
    old, _, _, _ = owner.binder(target)
    with old.held_lock():
        prior = json.loads(guard.read(EVIDENCE / "controller.private.log", expected=FAILED_LOG))
        guard.require(prior["request"] == REQUEST and prior["claimed"] is False
                      and prior["gpu_launch_attempted"] is False and prior["known_gpu_step"] is None
                      and prior["failure"]["detail_SHA256"] ==
                      sha256(b"EXACT_PRIOR_IDLE_RELEASE_ACCOUNTING").hexdigest(),
                      "exact unclaimed UTC identity refusal required")
        guard.require(not owner.run_dir(REQUEST).exists()
                      and all(owner.role_row(old, REQUEST, role) is None for role in ("pre", "gpu", "post"))
                      and guard.node_occupancy() == ({}, set()), "a model or other node owner already exists")
        grant = owner.scope(json.loads(guard.read(EVIDENCE / "root-grant.json")), REQUEST)
        release = json.loads(guard.read(EVIDENCE / "prior-release.json", expected=grant["prior_release_SHA256"]))
        physical = json.loads(guard.read(EVIDENCE / "standby-independent-post.json", expected=PHYSICAL_SHA))
        owner.release_document(grant, release)
        prior_row = grant["prior_holder"]
        utc_row = guard.exact_row("1103606.5814")
        guard.require(utc_row[:7] == prior_row[:7] and all(
            (datetime.fromisoformat(a) - datetime.fromisoformat(b)).total_seconds() == 28800
            for a, b in zip(prior_row[7:], utc_row[7:])) and release["source_SHA256"] == PHYSICAL_SHA
            and physical["accounting"][0] == "1103606.5838",
            "UTC correction must match the identical original holder and clean release")
        epoch = time.time()
        guard.require(180 < grant["deadline"] - epoch <= 2100, "original deadline cannot be extended")
        release["holder"] = utc_row
        out_release = EVIDENCE / "prior-release-utc.json"
        grant.update(prior_release_SHA256=guard.save(out_release, release), prior_holder=utc_row, epoch=epoch)
        owner.scope(grant, REQUEST)
        out_grant = EVIDENCE / "root-grant-utc.json"
        pin = guard.save(out_grant, grant)
    with (EVIDENCE / "controller-utc.private.log").open("xb") as log:
        process = subprocess.Popen([guard.PYTHON, "-I", "-S", "-B", str(STAGE / "host.py"), "start",
            "--request", REQUEST, "--auth", str(out_grant), "--auth-sha", pin, "--release", str(out_release)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    receipt = dict(request=REQUEST, controller_pid=process.pid, deadline=grant["deadline"],
                   original_release="1103606.5838", old_signal_repeated=False)
    guard.save(EVIDENCE / "dispatch-utc-outcome.json", receipt)
    return receipt
