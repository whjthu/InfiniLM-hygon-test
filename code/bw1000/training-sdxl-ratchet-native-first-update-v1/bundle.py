"""Derive the ratchet run from the already exercised native SDXL first update."""

from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "training-sdxl-cc0-native-first-update-v1"


def pin(raw):
    return {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}


def frozen(path, checksum):
    raw = path.read_bytes()
    if pin(raw)["SHA256"] != checksum:
        raise ValueError(f"Frozen source changed: {path.name}")
    return raw


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Original SDXL source anchor changed: {old[:64]}")
    return source.replace(old, new, 1)


def render():
    manifest = frozen(PREVIOUS / "SOURCE_FILES.json", "43ea65b262207ee619aaff20e087e1c241ece9483042e3ece3e789c83ccc4563")
    references = json.loads(manifest)
    run = frozen(PREVIOUS / "run.py", references["run.py"]["SHA256"]).decode()
    run = run[:run.index("INPUTS =")] + run[run.index("WEIGHTS ="):]
    start, end = run.index("def dataset("), run.index("def launch(")
    run = run[:start] + "from ratchet_input import dataset\n\n\n" + run[end:]
    run = replace(run, '        sys.path.insert(0, str(args.framework))',
                  '        overlay.with_name("ratchet_input.py").write_bytes(Path(__file__).with_name("ratchet_input.py").read_bytes())\n'
                  '        sys.path.insert(0, str(args.framework))')
    witness = frozen(PREVIOUS / "sdxl_cc0_witness.py", references["sdxl_cc0_witness.py"]["SHA256"]).decode()
    witness = witness[:witness.index("TOKENS = ")] + "from ratchet_input import CAPTION, match_native_view\n\n\n" + witness[witness.index("def require("):]
    witness = replace(witness, "        from PIL import Image\n", "")
    start, end = witness.index("        require(hashes in TOKENS"), witness.index('        shapes = {"pixels"')
    witness = witness[:start] + '''        require(batch["original_sizes"] == [(256, 256)] and batch["crop_top_lefts"] == [(0, 0)],
                "Unexpected native crop or source dimensions")
        role = match_native_view(self.data, batch["pixel_values"].detach().cpu(), transform, torch.equal)
''' + witness[end:]
    witness = replace(witness, "self.forward = dict(role=role, tokens_SHA256=list(hashes), operands=records,",
                      "self.forward = dict(role=role, caption_SHA256=CAPTION, tokens_SHA256=list(hashes), operands=records,")
    device = frozen(HERE.parent / "training-sdxl-cc0-native-first-update-owner-v3/device.py",
                    "2e6bc5e319b281df833c327b7a80a7e5c8eb15126a7531d2933050163c0d12fa").decode()
    device = replace(device, 'job == "1194900"', 'job == "1103606"')
    device = replace(device, '== "f13r4n03"', '== "f13r1n19"')
    files = {"run.py": run.encode(), "sdxl_cc0_witness.py": witness.encode(), "device.py": device.encode(),
             "ratchet_input.py": (HERE / "ratchet_input.py").read_bytes()}
    for name, raw in files.items():
        compile(raw, name, "exec")
    data = (json.dumps({name: pin(raw) for name, raw in files.items()}, sort_keys=True) + "\n").encode()
    return {**files, "SOURCE_FILES.json": data}
