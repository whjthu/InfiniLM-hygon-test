"""Derive the B10 reload owner from the exact-step checked training owner."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
PRIOR = HERE.with_name("training-hymotion-b10-first-update-owner-selector-v2")
EVIDENCE = HERE.parents[2] / "results/bw1000/2026-11-30/training-hymotion-b10-6219-real-first-update-and-6220-clean.json"
EVIDENCE_SHA = "a627e1a4ff9ed426d53dc989532639eac01c8bc111eb46337f61ff06607b7f29"


def pin(raw):
    return {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}


def one(text, old, new):
    if text.count(old) != 1:
        raise ValueError("exact production source anchor changed")
    return text.replace(old, new, 1)


SCIENCE = '''def science(work, row):
    raw, _ = read(work / "native.log", limit=16 << 20, private=True)
    markers = []
    for line in raw.decode(errors="replace").splitlines():
        if line.startswith("{") and '"native_b10_first_checkpoint_reload"' in line:
            markers.append(json.loads(line))
    need(len(markers) == 1, "EXACT_SINGLE_NATIVE_RELOAD_RESULT")
    result = markers[0]
    need(result["step"] == row[0] and result["case"] == "native_b10_first_checkpoint_reload"
         and result["backend_projection_SHA256"] == BACKEND
         and result["global_step"] == 1 and result["next_global_step"] == 2
         and result["next_data_epoch"] == 1 and result["next_data_cursor"] == 0
         and result["actual_training_forwards"] == result["completed_optimizer_updates"] == 0
         and result["optimizer_and_native_rng_exact"] is True
         and type(result["verified_adapter_tensors"]) is int and result["verified_adapter_tensors"] > 0
         and result["checkpoint_SHA256"] == ORIGIN_FILES["checkpoint-1/state.pt"]
         and result["export_SHA256"] == ORIGIN_FILES["adapter-final.safetensors"]
         and result["restored_adapter_SHA256"] == ORIGIN_ADAPTER
         and HEX.fullmatch(result["initial_adapter_SHA256"]) and result["initial_adapter_SHA256"] != ORIGIN_ADAPTER
         and result["formal_case_qualified"] is result["domain_effect_qualified"] is False,
         "EXACT_NATIVE_MODEL_ADAPTER_OPTIMIZER_AND_RNG_RESTORE")
    guard = doc(work / "durable/device.json", private=True)
    need(guard["step"] == row[0] and guard["visible_device_count"] == 1
         and guard["assigned_PCI"] in guard["physical_PCI"] and len(guard["physical_PCI"]) == 8,
         "EXACT_NATIVE_ONE_DEVICE_WITNESS")
    need(not (work / "durable/train").exists(), "NO_TRAINING_JOURNAL_OR_OUTPUT")
    for name, checksum in ORIGIN_FILES.items():
        read(ORIGIN / name, checksum, 512 << 20, collect=False)
    return result


'''


def render():
    raw = EVIDENCE.read_bytes()
    if pin(raw)["SHA256"] != EVIDENCE_SHA:
        raise ValueError("original production evidence changed")
    evidence = json.loads(raw)
    outcome = evidence["outcome"]
    worker = outcome["worker"]
    if (not outcome["passed"] or evidence["independent_readback"]["actual_updates"] != 1
            or not evidence["independent_readback"]["post_clean"] or worker["step"] != "1103606.6219"
            or evidence["scope"] != "c7466fcd287c4625aee89763bd39fecb"):
        raise ValueError("original checkpoint lacks independent production evidence")
    files = runpy.run_path(str(PRIOR / "render.py"))["render"]()
    script = (HERE / "reload_worker.py").read_bytes()
    stamp = pin(script)
    owner = files["owner.py"].decode()
    insertion = (
        'ORIGIN = RESULTS / "hymotion-b10-first-update-c7466fcd287c4625aee89763bd39fecb/durable/train"\n'
        f'ORIGIN_FILES = {worker["artifact_file_SHA256"]!r}\n'
        f'ORIGIN_ADAPTER = {worker["adapter_after"]!r}\n'
        f'RELOAD_WORKER = {stamp["SHA256"]!r}\n'
        f'RELOAD_WORKER_BYTES = {stamp["bytes"]}\n'
    )
    owner = one(owner, 'ROLES = ("pre", "gpu", "post")\n', 'ROLES = ("pre", "gpu", "post")\n' + insertion)
    owner = one(owner, '"snapshot.py", "slurm_accounting.py", "ASSETS.json", "DEPENDENCIES.json"}',
                '"snapshot.py", "slurm_accounting.py", "ASSETS.json", "DEPENDENCIES.json", "reload_worker.py"}')
    owner = one(owner, "    return len(framework), len(upstream), len(deps[\"members\"])",
                '    for name, checksum in ORIGIN_FILES.items():\n'
                '        read(ORIGIN / name, checksum, 512 << 20, collect=False)\n'
                '    return len(framework), len(upstream), len(deps["members"])')
    owner = one(owner, 'request != CPU_REQUEST, "EXACT_FRESH_B10_REQUEST"',
                'request not in {CPU_REQUEST, "c7466fcd287c4625aee89763bd39fecb"}, "EXACT_FRESH_B10_REQUEST"')
    if owner.count('"hymotion-b10-first-update-" + request') != 2:
        raise ValueError("work or label namespace changed")
    owner = owner.replace('"hymotion-b10-first-update-" + request', '"hymotion-b10-checkpoint-reload-" + request')
    owner = one(owner, '(HYHAL, "/opt/hyhal", "ro"))', '(HYHAL, "/opt/hyhal", "ro"), (ORIGIN, "/original-cp1", "ro"))')
    start = owner.index("def science(work, row):\n")
    end = owner.index("def launch(args):\n", start)
    owner = owner[:start] + SCIENCE + owner[end:]
    owner = one(owner, "planned_updates=1, planned_forwards=1,", "planned_updates=0, planned_forwards=0,")
    owner = one(owner, 'planned_updates=1, actual_updates=None if value["worker"] is None else 1,',
                'planned_updates=0, actual_updates=None if value["worker"] is None else 0,')
    guest = files["guest_guard.py"].decode()
    guest = one(guest, '"/training-runtime", "/opt/hyhal")]', '"/training-runtime", "/opt/hyhal", "/original-cp1")]')
    guest = one(guest, '    argv = [sys.executable, "-B", "-u", str(path),',
                '    reload_path = Path("/owner-code/reload_worker.py")\n'
                '    owner.read(reload_path, owner.RELOAD_WORKER, owner.RELOAD_WORKER_BYTES)\n'
                '    argv = [sys.executable, "-B", "-u", str(reload_path),')
    guest = one(guest, '"--output", "/output/train"]', '"--output", "/output/train", "--artifacts", "/original-cp1"]')
    files.update({"owner.py": owner.encode(), "guest_guard.py": guest.encode(), "reload_worker.py": script})
    for name, body in files.items():
        if name.endswith(".py"):
            compile(body, name, "exec")
    files["SOURCE_FILES.json"] = (json.dumps(
        {name: pin(body) for name, body in files.items() if name != "SOURCE_FILES.json"},
        sort_keys=True, indent=2) + "\n").encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = render()
    args.out.mkdir(mode=0o700)
    for name, raw in files.items():
        with (args.out / name).open("xb") as stream:
            stream.write(raw)
    print(json.dumps({"members": len(files) - 1, "manifest": pin(files["SOURCE_FILES.json"]), "GPU_GO": False}))


if __name__ == "__main__":
    main()
