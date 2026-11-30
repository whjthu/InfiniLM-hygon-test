"""Reuse the actual .5783 retained-noise generation route for one new CP20 arm."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
V1 = HERE.with_name("training-sdxl-seven-row-cp25-generation-v1")
BUNDLE_PIN = "2a496a6e4e0728a03c722f4a3181b3ce5c2a96ca3545e4c0007517c8cefcaf5e"
CLAIM_PATH = REPO / "coordination/tasks/training-sdxl-seven-cp25-six-af14798a7a13.json"
OWNER_PIN = "8d8fce86a83ceb9adb294c1fb51d97f97c8a93a5c5e25ec78f6def7429ada2fa"
PROOF = "results/bw1000/2026-11-30/sdxl-seven-cp10-to20-6046-ten-updates-and-independent-cp20.json"
PROOF_PIN = "006e2d1df5e9033f10e3085f2e7e3f017444221a454e45566ac9518cfb6c2586"
R33 = "results/bw1000/2026-11-28/specialized-sdxl-2675-native-full25-cp20-exact-recovery-and-checkpoints.json"
R33_PIN = "e5557e400bb7777d54c4e2c86d9595f946b81994847903e81e0faa7c3f5f9dfc"
CP20 = "results/sdxl-seven-row-native-cp10-to20-fe5eae971b634db09649d41456a0fa72/durable/once/resume/checkpoint-20"
COMPARE = "results/sdxl-seven-cp10to20-independent-state-691f9260e0764cd0bed17d37c092d56f/result.json"
BLOCK = ("af14798a7a13405f98aba6cbddd76869", "0e789c69218a4fcb9bfaa6d836e50a95",
         "fe5eae971b634db09649d41456a0fa72", "ca9dab66b1504d869c9facdce00e8495")


def digest(raw):
    return sha256(raw).hexdigest()


def read(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Unexpected frozen bytes for {path.name}")
    return raw


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Wrong frozen source anchor {old[:64]}")
    return source.replace(old, new, 1)


def members():
    raw = read(V1 / "bundle.py", BUNDLE_PIN)
    module = {"__name__": "original_six_development_bundle", "__file__": str(V1 / "bundle.py")}
    exec(compile(raw, str(V1 / "bundle.py"), "exec"), module)
    files = module["bundle"]()
    claim = json.loads(CLAIM_PATH.read_bytes())
    if any(digest(body) != claim["source"][name] for name, body in files.items()):
        raise ValueError("Original .5783 source map differs")
    owner = read(V1 / "owner.py", OWNER_PIN).decode()
    owner = once(owner, 'CKPT = ROOT / "results/sdxl-seven-row-native-full25-ca9dab66b1504d869c9facdce00e8495/durable/once/continuous/checkpoint-25"',
                 f'CKPT = ROOT / {CP20!r}\nCP20_COMPARE = ROOT / {COMPARE!r}')
    owner = owner.replace("sdxl-seven-cp25-six-", "sdxl-seven-recovered-cp20-six-").replace("/seven-cp25", "/seven-cp20")
    owner = once(owner, 'need(re.fullmatch(r"[a-f0-9]{32}", request),',
                 f'need(re.fullmatch(r"[a-f0-9]{{32}}", request) and request not in {BLOCK!r},')
    owner = once(owner, '(CKPT, "/seven-cp20", "ro"),', '(CKPT, "/seven-cp20", "ro"), (CP20_COMPARE, "/cp20-independent.json", "ro"),')
    owner = once(owner, "        checkpoint.verify(training, json.loads(raw))",
                 "        checkpoint.verify(training, json.loads(raw))\n        checkpoint.independent_compare(CP20_COMPARE)")
    owner = owner.replace("CP25_SHA256", "CP20_SHA256").replace("native SDXL CP25", "native SDXL recovered CP20")
    native = files["native.py"].decode().replace("CP25_SHA256", "CP20_SHA256")
    native = once(native, "args.checkpoint_manifest, args.training_proof, args.original,",
                  'args.checkpoint_manifest, args.training_proof, Path("/cp20-independent.json"), args.original,')
    native = once(native, "        checkpoint(args)\n        _, rows = original",
                  '        for path in (args.plan, args.r33_proof, args.training_proof, args.adapter,\n'
                  '                     args.checkpoint_manifest, Path("/cp20-independent.json"), args.original):\n'
                  '            readonly(path)\n        checkpoint(args)\n        _, rows = original')
    comp = once(files["comparison.py"].decode(), 'NEW_ARM = "seven_row_cp25"', 'NEW_ARM = "seven_row_recovered_cp20"')
    files.update({"owner.py": owner.encode(), "native.py": native.encode(), "comparison.py": comp.encode(),
                  "checkpoint.py": (HERE / "checkpoint.py").read_bytes() + b"\n",
                  "training-result.json": read(REPO / PROOF, PROOF_PIN), "r33-result.json": read(REPO / R33, R33_PIN)})
    for name, body in files.items():
        if name.endswith(".py"):
            compile(body, name, "exec")
    manifest = {"files": {name: dict(bytes=len(body), SHA256=digest(body)) for name, body in sorted(files.items())},
                "target_companions": {key: claim["source"][key] for key in ("base_owner.py", "placement.py")},
                "classification": "development_diagnostic", "planned_new_slots": 6, "regenerate_controls": 0,
                "GPU_GO": False}
    files["SOURCE_FILES.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    files = members()
    args.output.mkdir(mode=0o700)
    for name, raw in files.items():
        with (args.output / name).open("xb") as stream:
            stream.write(raw)
    print(digest(files["SOURCE_FILES.json"]))


if __name__ == "__main__":
    main()
