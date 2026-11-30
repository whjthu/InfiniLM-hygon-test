"""Render and authenticate existing MiniCPM carriers for the new one-update scope."""
import argparse
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from render import BLOCKED, HERE, swap, verify


ORIGINAL = HERE.parent / "training-minicpm-off-5725-resume25-v1"
MANIFEST = "fc51ca226ee3c6e13d1b6c8cedcb98f970cc165a887fac5e9ba8670c2b7b6173"
SCHEMA = "training80.minicpm-off-5725-cp3-half-lr-owner.v1"


def stage(publication):
    if re.fullmatch("[0-9a-f]{40}", publication) is None or publication == "585b305664f076f5d5e1880a126a187266cf4a4f":
        raise ValueError("EXACT_NEW_HALF_LR_SOURCE_PUBLICATION")
    text = verify(ORIGINAL / "prepare_host_stage.py",
                  "80f42090f6ac09a06604354667176307180a32d03736725cf3af2aef935d7722").decode()
    for before, after in (
        ('SOURCE = "585b305664f076f5d5e1880a126a187266cf4a4f"', f'SOURCE = "{publication}"'),
        ('MANIFEST = "4188fda5b057fb4a69a9aa74ebbb88db1cf14a2f21fd2ee1d57af37403900580"',
         f'MANIFEST = "{MANIFEST}"'),
        ('minicpm-off-5725-resume25-host-stage-claim.v1', 'minicpm-off-5725-cp3-half-lr-host-stage-claim.v1'),
        ('"e4f813cd3661443a896f56ff19dbb02c"}', ", ".join(f'"{r}"' for r in BLOCKED) + "}"),
        ('== (736, 23, 0)', '== (32, 1, 0)'),
    ):
        text = swap(text, before, after)
    ns = {"__name__": "half_lr_stage", "__file__": str(HERE / "carriers.py")}
    exec(compile(text, "half-lr-host-stage", "exec"), ns)
    return ns


def gpu_launcher():
    source = verify(ORIGINAL / "launch_resume.py",
                    "9575fdedd433f2d9b0b373ee0a8a2174091b92f24991ff44e860b72b0dc617df").decode()
    ns = {"__name__": "half_lr_launch", "__file__": str(HERE / "carriers.py")}
    exec(compile(source, "half-lr-original-gpu-launcher", "exec"), ns)
    original_render = ns["render"]

    def render():
        text = swap(original_render(), repr(ns["SCHEMA"]), repr(SCHEMA))
        text = swap(text,
                    "and hold['state'] == state\n              and NODE not in hold['nodes']",
                    "and hold['state'] in (state, 'RELEASED_BY_USER')\n"
                    "              and (hold['state'] != state or NODE not in hold['nodes'])")
        for expression, prior, new in (
            ("claim['planned_optimizer_updates']", 23, 1),
            ("claim['planned_native_forwards']", 736, 32),
            ("terminal['stage_result']['planned_optimizer_updates']", 23, 1),
            ("terminal['stage_result']['planned_native_forwards']", 736, 32),
        ):
            text = swap(text, f"{expression} == {prior}", f"{expression} == {new}")
        text = swap(text, "and claim['planned_native_forwards'] == 32,",
                    "and claim['planned_native_forwards'] == 32\n"
                    f"          and claim['scope'] not in {BLOCKED!r}\n"
                    f"          and claim['source_manifest_SHA256'] == {MANIFEST!r},")
        compile(text, "half-lr-gpu-launcher", "exec")
        return text

    ns["render"] = render
    return ns


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-publication", required=True)
    args, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    stage(args.source_publication)["main"]()
