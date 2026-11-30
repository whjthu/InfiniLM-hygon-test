"""Bind one verified standby release to the published teacher-forced owner."""

from hashlib import sha256
import json
import os
from pathlib import Path
from types import ModuleType


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
REQUEST = "6da514c15e7a42aa9b03bbd0a8215c39"
STAGE = ROOT / f"incoming/llava-clevr-teacher-forced-eos-v1-{REQUEST[:12]}-stage"
STAGE_SHA = "cbbb6276644e58c199aa522c1c394c04ba138e1a6485482db9ba1d0c2f3e8307"
HOST_SHA = "14ffc486bf3b48f241499c0e2d3f746431d74347f0782fafa940392a773515d8"
HANDOFF = "890a16e99c98aa594380554b18c3217932424775270411f54e77b6db5a379588"
GUARD = "0cac314f5f38d159d37c4e51b46628afccf975c7c5c75c6e0b18dd62bc8fd02b"
SUPPORT = ROOT / "incoming/llava-clevr-5000-val16-v4-7344da28bdbd-stage/support"


def run(publication, handoff, guard):
    if os.geteuid() != 154459 or sha256(handoff).hexdigest() != HANDOFF or sha256(guard).hexdigest() != GUARD:
        raise ValueError("exact UID and established handoff sources required")
    marker = (STAGE / "stage.json").read_bytes()
    if sha256(marker).hexdigest() != STAGE_SHA or json.loads(marker)["GPU_GO"] is not False:
        raise ValueError("exact previous stage required")
    text = handoff.decode("utf8")
    for before, after in (
        ('stage = ROOT / "incoming" / f"llava-clevr-5000-val16-v4-{OWNER[:12]}-stage"', f"stage = Path({str(STAGE)!r})"),
        ('stage / "support", OWNER, pci', f"Path({str(SUPPORT)!r}), OWNER, pci"),
        ('"llava-v4-n14-root-release-" + OWNER', '"llava-eos-rank-n14-release-" + OWNER'),
    ):
        if text.count(before) != 1:
            raise ValueError("exact proven standby handoff anchor required")
        text = text.replace(before, after, 1)
    module = ModuleType("qualified_eos_rank_handoff")
    exec(compile(text, "teacher_forced_handoff.py", "exec"), vars(module))
    stage_guard = STAGE / "standby_guard.py"
    with stage_guard.open("xb") as stream:
        stream.write(guard)
        stream.flush()
        os.fsync(stream.fileno())
    module.OWNER, module.STAGE_SHA256, module.HOST_SHA256 = REQUEST, STAGE_SHA, HOST_SHA
    module.STANDBY_REQUEST, module.HOLDER = "314fd32386384274ac7ac2809cbe6e4d", "1103606.5814"
    module.PLAN_SHA256 = "1d76bc8b9e3c9b7047becb8c8b8e9e7a2a6268dd230b339f34c0ee408dff4848"
    module.WORKER_SHA256 = "d384468e2ba9b95d388155dde96096fa7b76dad4f8bfa553a5b84441f124b04f"
    return module.run(publication, stage_guard)
