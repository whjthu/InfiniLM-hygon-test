"""Bind the corrected manifest to the existing MiniCPM stage and GPU carriers."""

import argparse
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render import FAILED_SCOPE, V1, V1_RENDER, exact


MANIFEST = "5c8447b4e6e23a7b68a61121bd5c201b6d5d784c5da0c077454db1bfb0ad202b"
SCHEMA = "training80.minicpm-off-5725-cp3-half-lr-owner.v2"


def carriers():
    original_render = V1 / "render.py"
    exact(original_render, V1_RENDER)
    original = runpy.run_path(str(original_render))
    path = V1 / "carriers.py"
    source = exact(path, "10f1feffc8ccdaa837d8c5b42698b2abbff32c18f42c39b90dc806232359a05f").decode()
    source = original["swap"](source, "from render import BLOCKED, HERE, swap, verify", "")
    scope = dict(__name__="half_lr_v2_carrier", __file__=str(path), HERE=V1,
                 BLOCKED=(*original["BLOCKED"], FAILED_SCOPE),
                 swap=original["swap"], verify=original["verify"])
    exec(compile(source, str(path), "exec"), scope)
    scope.update(MANIFEST=MANIFEST, SCHEMA=SCHEMA)
    return scope


def gpu_launcher():
    return carriers()["gpu_launcher"]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-publication", required=True)
    args, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    carriers()["stage"](args.source_publication)["main"]()
