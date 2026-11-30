"""Finish the original LLaVA handoff after a proved normal standby return."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import time
from types import ModuleType


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
REQUEST = "6da514c15e7a42aa9b03bbd0a8215c39"
STAGE = ROOT / f"incoming/llava-clevr-teacher-forced-eos-v1-{REQUEST[:12]}-stage"
STAGE_SHA = "cbbb6276644e58c199aa522c1c394c04ba138e1a6485482db9ba1d0c2f3e8307"
HOST_SHA = "14ffc486bf3b48f241499c0e2d3f746431d74347f0782fafa940392a773515d8"
GUARD_SHA = "0cac314f5f38d159d37c4e51b46628afccf975c7c5c75c6e0b18dd62bc8fd02b"
SUPPORT = ROOT / "incoming/llava-clevr-5000-val16-v4-7344da28bdbd-stage/support"
EVIDENCE = ROOT / "results" / ("llava-eos-rank-n14-release-" + REQUEST)
HOLDER = "1103606.5814"
HOLDER_SCOPE = "314fd32386384274ac7ac2809cbe6e4d"
ORIGINAL_OUTCOME_SHA = "d5fc3115f7f0ed287783ac0bf1e1bb689c6be0fafd3840cebc57e126174c32a8"
SIGNAL_SHA = "b2b30727c04a80a0d99218da833ee5430f79ca6131618ed3408914e0e40f0db1"
TERMINAL_SHA = "f24cdb3433a8748f3aae04694a7508546c87f0f4f9e4afa7cfcf21a9a0fae8ef"


def load_module(path, pin, name):
    raw = path.read_bytes()
    if path.resolve(strict=True) != path or not 0 < len(raw) <= 128 << 10 or sha256(raw).hexdigest() != pin:
        raise ValueError("bound handoff source changed")
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(raw, module.__file__, "exec"), vars(module))
    return module


def complete(publication):
    if os.geteuid() != 154459 or not re.fullmatch(r"[0-9a-f]{40}", publication):
        raise ValueError("exact host UID and publication required")
    owner = load_module(STAGE / "host.py", HOST_SHA, "rank_owner")
    guard = load_module(STAGE / "standby_guard.py", GUARD_SHA, "rank_standby_guard")
    guard.HOLDER, guard.STANDBY_REQUEST = HOLDER, HOLDER_SCOPE
    guard.STANDBY_LABEL = f"training80-dcu-standby-{HOLDER_SCOPE[:12]}-{guard.NODE}"
    guard.STANDBY = ROOT / "results" / ("training80-dcu-standby-" + HOLDER_SCOPE)
    target, _, _ = owner.staged(REQUEST, STAGE_SHA)
    old, _, _, _ = owner.binder(target)
    with old.held_lock():
        prior = json.loads(guard.read(EVIDENCE / "dispatch-outcome.json", expected=ORIGINAL_OUTCOME_SHA))
        signal = json.loads(guard.read(EVIDENCE / "standby-signal-result.json", expected=SIGNAL_SHA))
        normal = json.loads(guard.read(guard.STANDBY / guard.NODE / "terminal.json", expected=TERMINAL_SHA))
        guard.require(prior["owner"] == REQUEST and prior["controller_invoked"] is False
                      and prior["incumbent_signal_intent"] is True and signal["rc"] == 0
                      and (normal["node"], normal["step"], normal["state"]) == (guard.NODE, HOLDER, "WORKER_RETURNED"),
                      "original failed confirmation and normal return required")
        guard.require(not owner.run_dir(REQUEST).exists()
                      and not any((EVIDENCE / name).exists() for name in ("standby-post-intent.json", "root-grant.json"))
                      and all(owner.role_row(old, REQUEST, role) is None for role in ("pre", "gpu", "post"))
                      and guard.node_occupancy() == ({}, set()), "prior launch or independent check already exists")
        holder = guard.exact_row(HOLDER)
        guard.require(holder[1:4] == [guard.STANDBY_LABEL, "COMPLETED", "0:0"]
                      and holder[5:7] == [guard.NODE, "cpu=8,gres/dcu=8,mem=16G,node=1"],
                      "original standby did not terminate normally in accounting")
        _, _, worker = guard.standby_receipts()
        pci = worker["pci"]
        guard.save(EVIDENCE / "complete-handoff-intent.json", dict(
            request=REQUEST, publication=publication, holder=HOLDER, no_resignal=True, prior_outcome_SHA256=ORIGINAL_OUTCOME_SHA))
        pin = guard.independent_release(EVIDENCE, SUPPORT, REQUEST, pci)
        verified = json.loads(guard.read(EVIDENCE / "standby-independent-post.json", expected=pin))
        release = EVIDENCE / "prior-release.json"
        release_sha = guard.save(release, dict(request=REQUEST, parent=guard.PARENT, node=guard.NODE,
                                 holder=holder, independent_physical_clean=True, worker_returned=True, source_SHA256=pin))
        epoch = time.time()
        grant = dict(request=REQUEST, parent=guard.PARENT, node=guard.NODE, stage_SHA256=STAGE_SHA,
                     prior_holder=holder, prior_release_SHA256=release_sha, epoch=epoch, deadline=epoch + 2100,
                     root_GO=True, ordinary_excluded=True, idle_release_clean=True, port=guard.PORT,
                     boot=verified["physical"]["boot_id"], pci=sorted(pci))
        owner.scope(grant, REQUEST)
        grant_path = EVIDENCE / "root-grant.json"
        grant_sha = guard.save(grant_path, grant)
    with (EVIDENCE / "controller.private.log").open("xb") as log:
        child = subprocess.Popen([guard.PYTHON, "-I", "-S", "-B", str(STAGE / "host.py"), "start",
             "--request", REQUEST, "--auth", str(grant_path), "--auth-sha", grant_sha, "--release", str(release)],
             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    result = dict(owner=REQUEST, incumbent=HOLDER, no_resignal=True, controller_pid=child.pid,
                  independent_release_step=verified["accounting"][0], independent_release_SHA256=pin,
                  deadline=grant["deadline"])
    guard.save(EVIDENCE / "complete-handoff-outcome.json", result)
    return result
