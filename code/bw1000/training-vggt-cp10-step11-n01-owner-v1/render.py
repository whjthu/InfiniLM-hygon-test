"""Assemble exact .3493 ancestor and published CP11 package with an n01 owner."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANCESTOR = HERE.parent / "training-vggt-r45-original1318-resume10-n19-v3"
PAIR = HERE.parent / "training-vggt-original1318-cp10-step11-lr-pair-v1"
ANCESTOR_SHA = "febca5a8eb33d91096596ea6ba21457e07329baf58c6354f203d5b5ac81b801d"
PAIR_SHA = "2ec88feec7f701d48d8722a7e5200e82241299d2255c3bbf4b026cd80dc2dc59"
OLD = {"owner.py", "launch.py", "resume_bindings.py", "data_contract.py", "domain_overlay.py",
       "tum_vggt_pair.py", "UPSTREAM_FILES.json", "held_child.py", "slurm_accounting.py", "snapshot.py", "assigned_kfd.py"}
NEW = {"worker.py", "experiment.py", "read_cp11.py"}


def pin(raw):
    return {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}


def select(source, digest, members, *, nested=False):
    raw = (source / "SOURCE_FILES.json").read_bytes()
    if pin(raw)["SHA256"] != digest:
        raise ValueError("EXACT_PUBLISHED_VGGT_ANCESTOR")
    manifest = json.loads(raw)
    if nested:
        manifest = manifest["files"]
    files = {name: (source / name).read_bytes() for name in members}
    if any(pin(body) != manifest[name] for name, body in files.items()):
        raise ValueError("EXACT_ORIGINAL_ASSET_OR_WORKER_BYTES")
    return files


def render(out):
    files = {f"src/{name}": raw for name, raw in select(ANCESTOR, ANCESTOR_SHA, OLD, nested=True).items()}
    files.update({f"pair/{name}": raw for name, raw in select(PAIR, PAIR_SHA, NEW).items()})
    files["pair/resume_bindings.py"] = files["src/resume_bindings.py"]
    for name in ("host.py", "probe.py"):
        files[name] = (HERE / name).read_bytes()
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    manifest = (json.dumps({name: pin(raw) for name, raw in files.items()}, sort_keys=True) + "\n").encode()
    out.mkdir(mode=0o700)
    for name, raw in {**files, "SOURCE_FILES.json": manifest}.items():
        path = out / name
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
    return sha256(manifest).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    print(render(ap.parse_args().out))
