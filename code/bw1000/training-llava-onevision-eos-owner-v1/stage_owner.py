"""Stage the bounded LLaVA EOS owner and one exposed PNG without starting Slurm."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from types import ModuleType

from derive_owner import derive


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
FROZEN_OWNER = ROOT / "incoming/llava-clevr-5000-val16-v4-7344da28bdbd-stage/host.py"
EXPOSED = ROOT / "incoming/training-llava-clevr-native64-cpu-v1-d14768cf8bac/input/images/CLEVR_train_014344.png"


def stage(request):
    if not re.fullmatch(r"[a-f0-9]{32}", request) or os.geteuid() != 154459:
        raise ValueError("invalid EOS stage authority")
    if FROZEN_OWNER.resolve(strict=True) != FROZEN_OWNER or FROZEN_OWNER.stat().st_size > 128 << 10:
        raise ValueError("invalid frozen owner file")
    controller = derive(FROZEN_OWNER.read_bytes())
    namespace = ModuleType("staged_eos_owner")
    namespace.__file__ = str(FROZEN_OWNER)
    exec(compile(controller, namespace.__file__, "exec"), vars(namespace))
    api = namespace
    before = EXPOSED.lstat()
    if EXPOSED.name != api.EXPOSED_NAME or not stat.S_ISREG(before.st_mode) or before.st_size != 193647:
        raise ValueError("invalid original exposed PNG extent")
    png = api.read(EXPOSED, api.EXPOSED_PIN, 193647)
    target = api.stage_dir(request)
    if target.parent.resolve(strict=True) != target.parent:
        raise ValueError("noncanonical EOS stage parent")
    target.mkdir(mode=0o700)
    (target / "exposed").mkdir(mode=0o700)
    api.put(target / "exposed" / api.EXPOSED_NAME, png)
    api.put(target / "host.py", controller)
    marker = dict(request=request, host_SHA256=sha256(controller).hexdigest(),
                  worker_manifest_SHA256=api.EOS_MANIFEST, exposed_SHA256=api.EXPOSED_PIN,
                  requests_SHA256=api.REQUESTS, images_SHA256=api.IMAGES, GPU_GO=False)
    stage_sha = api.put(target / "stage.json", api.wire(marker))
    checked_target, reading, reading_sha = api.staged(request, stage_sha)
    if (checked_target, reading, reading_sha) != (target, marker, stage_sha):
        raise ValueError("exact EOS stage readback differs")
    return dict(marker, stage_SHA256=stage_sha, stage_path=str(target), Slurm_steps=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    os.umask(0o077)
    print(json.dumps(stage(parser.parse_args().request), sort_keys=True), flush=True)
