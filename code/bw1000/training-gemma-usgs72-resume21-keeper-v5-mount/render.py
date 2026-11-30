"""Derive the mount correction from the pinned v4 keeper."""
import argparse
import importlib.util
import json
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
V4 = HERE.parent / "training-gemma-usgs72-resume21-keeper-v4"
PINS = {
    "render.py": "13e0cf6d28e5b4cb061cbf7593da51e1493ece23c27a36b79c508c9641460a3a",
    "observer.inc.py": "1e613c88f9386e44af4f603f1d309f3324d1268dc35143568f0e7e769249f42e",
    "test_local.py": "0fb3fbcf1c0dd6eb8be84dd621d32b91fe49f2e4e707b5728aedf9ee3cd5b961",
}


def v4_source():
    files = {name: (V4 / name).read_bytes() for name in PINS}
    if {name: sha256(body).hexdigest() for name, body in files.items()} != PINS:
        raise ValueError("V4 source pin differs")
    spec = importlib.util.spec_from_file_location("gemma_v4", V4 / "render.py")
    v4 = importlib.util.module_from_spec(spec)
    exec(compile(files["render.py"], str(V4 / "render.py"), "exec"), vars(v4))
    return v4, files["test_local.py"]


def generate():
    v4, _ = v4_source()
    raw = v4.keeper_bytes()
    helper = (HERE / "mount.inc.py").read_text(encoding="utf-8")
    text = raw.decode()
    before = "def finalized_preview(proof, active_pin, physical_pin):"
    if text.count(before) != 1:
        raise ValueError("preview anchor differs")
    text = text.replace(before, helper + "\n\n" + before, 1)
    before = '    result["exec_argv"] = argv[:-1] + [shell]\n    return result'
    after = '    result["exec_argv"] = argv[:-1] + [shell]\n    return mount_geometry(result)'
    if text.count(before) != 1:
        raise ValueError("preview return differs")
    text = text.replace(before, after, 1)
    # Wrap both actual owner calls without changing their arguments.
    for start, end in (('            geometry = owner.gpu_argv(', '            need(geometry["gpus"]'), ('    geometry = owner.gpu_argv(', '    need(geometry == command_file')):
        a = text.index(start)
        b = text.index(end, a)
        block = text[a:b]
        if block.count("owner.gpu_argv(") != 1 or not block.rstrip().endswith("))"):
            raise ValueError("geometry call differs")
        block = block.replace("owner.gpu_argv(", "mount_geometry(owner.gpu_argv(", 1).rstrip() + ")\n"
        text = text[:a] + block + text[b:]
    compile(text, "keeper.py", "exec")
    return text.encode()


def deployment():
    v4, test = v4_source()
    prepare = (V4.with_name("training-gemma-usgs72-resume21-keeper-v3") / "prepare.py").read_bytes()
    if sha256(prepare).hexdigest() != v4.PREPARE_SHA:
        raise ValueError("Frozen V3 prepare differs")
    prepare = v4.patch(prepare, (
        ('"247fa3682a11", "66e39b4b1aeb"))',
         f'"247fa3682a11", "66e39b4b1aeb", "{v4.OLD_PREFIX}"))'),
    ))
    files = {
        "keeper.py": generate(),
        "prepare.py": prepare,
        "test_local.py": test,
        "HANDOFF.md": (HERE / "HANDOFF.md").read_bytes(),
    }
    all_pins = {name: {"bytes": len(body), "SHA256": sha256(body).hexdigest()} for name, body in files.items()}
    manifest = (json.dumps(all_pins, sort_keys=True, indent=2) + "\n").encode()
    return {**files, "SOURCE_FILES.json": manifest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = deployment()
    args.output.mkdir(mode=0o700)
    for name, raw in files.items():
        with (args.output / name).open("xb") as out:
            out.write(raw)
    print(sha256(files["SOURCE_FILES.json"]).hexdigest())


if __name__ == "__main__":
    main()
