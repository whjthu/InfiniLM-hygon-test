"""Render the held-out CP25 evaluation from the qualified MiniCPM Swift pilot."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "training-minicpm-off-eval14-native-v1"
ORIGINAL_MANIFEST = "ad42dd860c9e53e30f3e577c451132e6e7e84956d0d45346f6b0a765b1570b6a"
INVENTORY = "a19000c6a6f2afd06ce7b29d35afc5451cf4e28c6c6376189fe945aa444a9989"
FILES = {
    "adapter_config.json": {"bytes": 1230, "SHA256": "331a767f39acd369e92dc24f87286b1d8eb00b3c3525ed91f96a96bc6ea00e31"},
    "adapter_model.safetensors": {"bytes": 43346432, "SHA256": "1942ff5d4607f3ab2af384b8084d12d8b3c7dfe6bf1e3fa034070a6b0de27166"},
}
ADAPTER = dict(SHA256="e6d2f1f60bc7ba3836ab94abb43bc7f0463282eed891550c4d2e96cf59cd1001",
               elements=10822656, finite=True, floating_elements=10822656, floating_l2=31.536930945539215, tensors=372)


def pin(data):
    return {"bytes": len(data), "SHA256": sha256(data).hexdigest()}


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Frozen pilot anchor differs: {old[:72]}")
    return source.replace(old, new, 1)


def original():
    raw = (ORIGINAL / "SOURCE_FILES.json").read_bytes()
    if pin(raw)["SHA256"] != ORIGINAL_MANIFEST:
        raise ValueError("Qualified pilot manifest differs")
    records = json.loads(raw)["files"]
    files = {name: (ORIGINAL / name).read_bytes() for name in records}
    if any(pin(body) != records[name] for name, body in files.items()):
        raise ValueError("Qualified pilot member bytes differ")
    return files


def render():
    source = original()
    contract = source["contract.py"].decode()
    start, end = contract.index("TRAIN = "), contract.index("ARMS = ")
    contract = contract[:start] + f'''TRAIN = ROOT / "results/training-minicpm-off-order2-miopen-5be85fdaad2d"
CP25 = TRAIN / "resumed/train/checkpoint-25"
CP_INVENTORY_SHA = {INVENTORY!r}
CP_FILES = {FILES!r}
CP_ADAPTER = {ADAPTER!r}
''' + contract[end:]
    start, end = contract.index("def archive("), contract.index("def generation(")
    contract = contract[:start] + contract[end:]

    host = source["host.py"].decode()
    start, end = host.index("    reload_rows = "), host.index("    adapter = {}")
    host = host[:start] + '''    from checkpoint import verify
    cp_inventory, reload = verify(query, COLS)
    prompts = inputs(INPUT)
''' + host[end:]
    host = replace(host, "CP_RELOAD_SHA, ", "")
    host = replace(host, "RELOAD_ROW, ROOT, TRAIN, actual_reload,", "ROOT,")
    host = replace(host, '"training-minicpm-off-eval14-native-"', '"training-minicpm-off-eval14-cp25-"')
    host = replace(host, '{"contract.py","host.py","native.py","check_local.py","HANDOFF.md"}',
                   '{"contract.py","host.py","native.py","checkpoint.py"}')
    host = replace(host, "tres[\"mem\"]==\"64000M\"", 'tres["mem"] in {"64000M", "62.50G", "62.5G"}')
    host = replace(host, '         "EXACT_NATIVE_TERMINAL_TRES")\n    if not',
                   '         "EXACT_NATIVE_TERMINAL_TRES")\n    result["submitted"] = True\n    if not')
    host = replace(host, '"--jobid="+parent,"--job-name="+label(request)',
                   '"--threads=1","--jobid="+parent,"--job-name="+label(request)')
    native = source["native.py"].decode()
    native = replace(native, 'ADAPTER = "minicpm_off_cp2"', 'ADAPTER = "minicpm_off_cp25"')
    rendered = {"contract.py": contract.encode(), "checkpoint.py": (HERE / "checkpoint.py").read_bytes(),
                "host.py": re.sub(r"CP2(?!5)|cp2(?!5)", lambda m: m[0] + "5", host).encode(),
                "native.py": re.sub(r"CP2(?!5)|cp2(?!5)", lambda m: m[0] + "5", native).encode()}
    for name, body in rendered.items():
        compile(body, name, "exec")
    manifest = json.dumps({"files": {name: pin(body) for name, body in rendered.items()}}, sort_keys=True) + "\n"
    return {**rendered, "SOURCE_FILES.json": manifest.encode()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(mode=0o700)
    files = render()
    for name, body in files.items():
        with (output / name).open("xb") as handle:
            handle.write(body)
    print(pin(files["SOURCE_FILES.json"])["SHA256"])
