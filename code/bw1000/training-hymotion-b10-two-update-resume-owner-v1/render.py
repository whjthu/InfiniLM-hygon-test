"""Derive a source-closed owner from the GPU-qualified exact-selector owner."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SELECTOR = HERE.parent / "training-hymotion-b10-first-update-owner-selector-v2/render.py"
SELECTOR_SHA = "96db0b5c2aea25446ef5240aa1b3260700d9c9ea5ae26781bae40cad4a32c372"
QUALIFIED_OWNER_MANIFEST = "548769bf1d58821f3691afc1af124dcabdccac66e6aef8a2008072e9c10e3ea5"
RESULTS = HERE.parents[2] / "results/bw1000/2026-11-30"
ARCHIVE = "a627e1a4ff9ed426d53dc989532639eac01c8bc111eb46337f61ff06607b7f29"
DATA_ARCHIVE = "cae81ce5a25f8b51c6ce80fbf76ac34229c1028e84b93caefabe2c998efa9046"
OLD_REQUEST = "c7466fcd287c4625aee89763bd39fecb"


def pin(raw):
    return {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}


def archive(name, expected):
    raw = (RESULTS / name).read_bytes()
    if pin(raw)["SHA256"] != expected:
        raise ValueError("EXACT_HISTORIC_HY_MOTION_ARCHIVE")
    return json.loads(raw)


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError("EXACT_OWNER_EDIT_ANCHOR " + old)
    return source.replace(old, new)


def render(out: Path):
    first = archive("training-hymotion-b10-6219-real-first-update-and-6220-clean.json", ARCHIVE)
    data = archive("training-hymotion-dual-5851-native-full128-cache-and-training-reader.json", DATA_ARCHIVE)
    independent = first["independent_readback"]
    data_rows = data["worker"]["inputs"]
    if (first["scope"] != OLD_REQUEST or not independent["scientific_passed"] or not independent["post_clean"]
            or independent["exact_accounting"]["gpu"][0] != "1103606.6219"
            or data_rows[1]["case"] != "published_B11_left_turn_development"
            or data_rows[1]["role"] != "development-text-control"):
        raise ValueError("EXACT_NATIVE_6219_AND_B11_DEVELOPMENT_ROLE")
    spec = importlib.util.spec_from_file_location("exact_selector", SELECTOR)
    selector = importlib.util.module_from_spec(spec)
    source = SELECTOR.read_bytes()
    if pin(source)["SHA256"] != SELECTOR_SHA:
        raise ValueError("EXACT_PUBLISHED_SELECTOR_SOURCE")
    exec(compile(source, str(SELECTOR), "exec"), vars(selector))
    members = selector.render()
    if pin(members.pop("SOURCE_FILES.json"))["SHA256"] != QUALIFIED_OWNER_MANIFEST:
        raise ValueError("EXACT_ACTUAL_6219_OWNER_MANIFEST")
    owner = members["owner.py"].decode()
    guest = members["guest_guard.py"].decode()
    owner = replace(owner, "One controlled n14 GPU attempt for the .6156-qualified B10 input.",
                    "One controlled B10 continuation pair on the admitted n14 DCU.")
    owner = replace(owner, 'request != CPU_REQUEST', f'request not in {{CPU_REQUEST, "{OLD_REQUEST}", "b84752ce860b4c4eb2fbf8e08e7bedaf"}}')
    if owner.count('"hymotion-b10-first-update-" + request') != 2:
        raise ValueError("EXACT_NEW_SCOPE_AND_LABEL_ANCHORS")
    owner = owner.replace('"hymotion-b10-first-update-" + request', '"hymotion-b10-cp1to2-v1-" + request')
    owner = replace(owner, '"snapshot.py", "slurm_accounting.py", "ASSETS.json", "DEPENDENCIES.json"}',
                    '"snapshot.py", "slurm_accounting.py", "ASSETS.json", "DEPENDENCIES.json",\n'
                    '                "paired_worker.py", "pair_contract.py"}')
    old = owner[owner.index("def science("):owner.index("def launch(")]
    owner = replace(owner, old, '''def science(work, row):
    from pair_contract import compare

    guard = doc(work / "durable/device.json", private=True)
    need(guard["request"] == work.name.removeprefix("hymotion-b10-cp1to2-v1-") and
         guard["step"] == row[0] and guard["visible_device_count"] == 1 and
         guard["assigned_PCI"] in guard["physical_PCI"] and len(set(guard["physical_PCI"])) == 8,
         "EXACT_PAIR_SINGLE_NUMBERED_DEVICE")
    output = work / "durable/train"
    sealed = doc(output / "pair-result.json", private=True)
    result = compare(output, row[0])
    need(sealed == dict(result, error=None) and result["recovered_exactly"],
         "EXACT_INDEPENDENT_FULL_PAIR_AND_NATIVE_ARTIFACTS")
    return result


def partial(work, row):
    result = work / "durable/train/pair-result.json"
    if row is None or not result.is_file():
        return None
    try:
        value = doc(result, private=True)
        need(value["step"] == row[0] and value["planned_updates"] == 3 and
             value["case"] == "native_flow_matching_b10_cp1_to2", "EXACT_FAILURE_PAIR_SCOPE")
        if value["actual_updates"] == 3:
            from pair_contract import compare
            need(value == dict(compare(result.parent, row[0]), error=None), "EXACT_DIVERGED_PAIR_READBACK")
        return value
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"actual_updates": None, "planned_updates": 3, "error": error_record(exc)}


''')
    owner = replace(owner, "planned_updates=1, planned_forwards=1",
                    'planned_updates=3, planned_forwards=3, native_partial=partial(work, rows.get("gpu"))')
    owner = replace(owner, 'planned_updates=1, actual_updates=None if value["worker"] is None else 1,',
                    'planned_updates=3, actual_updates=None if value["worker"] is None else 3,\n'
                    '                native_partial=partial(work, value["rows"].get("gpu")),')
    guest = replace(guest, "str(path), \"--framework\"", '"/owner-code/paired_worker.py", "pair", "--framework"')
    members.update({"owner.py": owner.encode(), "guest_guard.py": guest.encode(),
                    "paired_worker.py": (HERE / "paired_worker.py").read_bytes(),
                    "pair_contract.py": (HERE / "pair_contract.py").read_bytes()})
    for name, raw in members.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    manifest = (json.dumps({name: pin(raw) for name, raw in members.items()}, indent=2, sort_keys=True) + "\n").encode()
    out.mkdir(mode=0o700)
    for name, raw in {**members, "SOURCE_FILES.json": manifest}.items():
        with (out / name).open("xb") as stream:
            stream.write(raw)
    return pin(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(render(parser.parse_args().out), sort_keys=True))
