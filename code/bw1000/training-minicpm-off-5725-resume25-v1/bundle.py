"""Build the checkpoint-2 resume package with the qualified V4 mount and owner."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
V4 = HERE.parent / "training-minicpm-off-native-ordered-adamw-private-miopen-v4"
V4_MANIFEST = "bb47e74a85630f1d80946c3e698cf1c509a549b9e267e5442d6a999c976c9257"
NEW = ("resume_binding.py", "resume_callback.py", "resume_render.py", "resume_runtime.py")


def digest(raw):
    return sha256(raw).hexdigest()


def patch(raw, old, new):
    require = raw.count(old) == 1
    if not require:
        raise ValueError(f"Unexpected V4 stage anchor: {old[:72]!r}")
    return raw.replace(old, new, 1)


def render():
    builder = V4 / "bundle.py"
    scope = {"__file__": str(builder), "__name__": "base_minicpm_v4"}
    exec(compile(builder.read_bytes(), str(builder), "exec"), scope)
    base = scope["render"]()
    if digest(base.pop("SOURCE_FILES.json")) != V4_MANIFEST:
        raise ValueError("Unexpected MiniCPM V4 manifest")
    stage = patch(base["stage.py"], b"from render_owner import OWNER_DEPS, render_owner",
                  b"from render_owner import OWNER_DEPS\n"
                  b"from resume_render import RUNTIME_MEMBERS, owner as render_owner, worker as render_worker")
    stage = patch(stage, b'"mount_observation.py", "private_lock.py")',
                  b'"mount_observation.py", "private_lock.py", *RUNTIME_MEMBERS)')
    stage = patch(stage, b"planned_native_forwards=64, planned_optimizer_updates=2",
                  b"planned_native_forwards=736, planned_optimizer_updates=23")
    base["stage.py"] = stage
    base.update({name: (HERE / name).read_bytes() for name in NEW})
    for name, raw in base.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    manifest = {name: {"bytes": len(raw), "SHA256": digest(raw)} for name, raw in base.items()}
    record = json.dumps({"files": manifest}, sort_keys=True, separators=(",", ":")) + "\n"
    return {**base, "SOURCE_FILES.json": record.encode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = render()
    args.output.mkdir(mode=0o700)
    for name, data in files.items():
        with (args.output / name).open("xb") as stream:
            stream.write(data)
    print(digest(files["SOURCE_FILES.json"]))


if __name__ == "__main__":
    main()
