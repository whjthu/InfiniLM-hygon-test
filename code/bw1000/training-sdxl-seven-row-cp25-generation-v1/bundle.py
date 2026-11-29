"""Retarget the verified six-pair native SDXL generator to the seven-row CP25."""

from hashlib import sha256
from pathlib import Path


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "training-sdxl-cc0-four-row-cp25-three-arm-v2"
BASE = {
    "native.py": "4ca68d057668d1dd67f4e103d8bb12ee3b65151ebc37f5c0784700b5ec98cf17",
    "comparison.py": "3aa8d8a95c722fbafd5541436c961b0b1dbc135bfcfd6656984cfd21dbee6c1d",
    "plan.py": "fbd7c575e2bdbc582bcf306c72a989b6764c81e7eb1ccaf161c079ec6b7bb1a8",
    "scheduler_bridge.py": "aa2bd2ebc7b535c1d674000d48852a329f403e4175b46fecdb2955f866e961d5",
    "PLAN.json": "b4287b48cff81e86c740d446fa6314514f4102bad86f323dee6d83d679299dc4",
}


def exact(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Wrong frozen source {path.name}")
    return raw


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Wrong frozen source anchor {old}")
    return source.replace(old, new, 1)


def bundle():
    files = {name: exact(PREVIOUS / name, checksum) for name, checksum in BASE.items()}
    old = files["comparison.py"].decode()
    # The verified original controls, noise reader and seal stay byte-identical.
    begin = old.index("def results(")
    end = old.index("def compose(")
    header = '''"""Bind the seven-row CP25 and retain the original native generation ledger."""

import json
from pathlib import Path
from plan import CONFIG, HEX, digest, need, put, read, same_noise, wire
from checkpoint import ADAPTER_SHA, CHECKPOINT_SHA, NEW_TRAIN_REQUEST, checkpoint

NEW_ARM = "seven_row_cp25"
OLD_REQUEST = "94f0acaeec614c5fa9715033ae1a755d"
OLD_RESULT = "d14e800d2744556a67b9410898522915b3938d52f79080f2f50a6d1751c8a08f"
OLD_LATENTS = "97fd295d028a65269ee428d016eefc68d7d3ba80a59be7108682159cb61b4fe8"
KEYS = ("pair", "family", "replicate", "seed", "prompt_SHA256")


'''
    files["comparison.py"] = (header + old[begin:end]).encode()
    native = files["native.py"].decode()
    native = replace(native, 'ADAPTER = "four_row_cp25"', 'ADAPTER = NEW_ARM')
    native = replace(native, 'job == "1194900"', 'job == "1103606"')
    native = replace(native, '== "f13r4n03"', '== "f13r1n19"')
    files["native.py"] = replace(native, 'six new four-row CP25 images', 'six new seven-row CP25 images').encode()
    files["checkpoint.py"] = (HERE / "checkpoint.py").read_bytes()
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    return files
