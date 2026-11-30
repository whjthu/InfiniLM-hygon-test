"""Render a small native CPU scheduler check and one prospective observer replacement."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PRIOR = HERE.parent / "training-gemma-vizwiz-live-loader-CPU-v1/render.py"
PRIOR_SHA = "bedd7402b524a18f8714f1bbf45a4cd2c637b4f4143a197baf5130370f9cd773"
PRIOR_MANIFEST = "e9f630fcba54eaa957caf84c0380e9b01777d8b6de482a3e449b4ac15e7366f1"
BASE = HERE.parent / "training-gemma-vizwiz-three-updates-native-v2/runtime_observer.py"
BASE_SHA = "1c1751d9fa8b2c1e39b435e4d3bf40fb2e54e6c2d58ccd85acfb35a4a8104749"
ARCHIVE = REPO / "results/bw1000/2026-11-30/training-vizwiz-6150-eight-rank-native-loader-warmup-boundary.json"
ARCHIVE_SHA = "2d760cf87ce52b0143d76e346b2aefc4470496b8d093b820a2e2c5fc33ba489a"
SOURCE_READ_SHA = "f2d940290d09073398d8fb24ed5bf030ff357a2d48b6aeb1d438746617559a96"
SCHEDULER_READ_SHA = "4d4fdac979a044da7156778a14b9e03d459049e23553d5751d7aa37da0ca266f"


def tag(raw):
    return dict(bytes=len(raw), SHA256=sha256(raw).hexdigest())


def exact(path, pin):
    raw = path.read_bytes()
    if tag(raw)["SHA256"] != pin:
        raise ValueError("EXACT_ORIGINAL_SOURCE_OR_EVIDENCE")
    return raw


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError("EXACT_ORIGINAL_WARMUP_ANCHOR")
    return text.replace(old, new, 1)


def verify_evidence():
    value = json.loads(exact(ARCHIVE, ARCHIVE_SHA))
    rows = value["reports"]
    if (value["accounting_UTC"][0] != "1103606.6150" or value["accounting_UTC"][2:4] != ["COMPLETED", "0:0"]
        or value["failed_GPU_step"] != "1103606.6141" or value["actual_native_sampler_rows"] != 800
        or len(rows) != 1 or rows[0]["ranks"] != list(range(8))):
        raise ValueError("EXACT_ACTUAL_6150_EIGHT_RANK_CPU_EVIDENCE")
    predicates = rows[0]["scalar"]["predicates"]
    if len(predicates) != 14 or [name for name, passed in predicates.items() if passed is not True] != [
            "args_no_explicit_warmup_steps"]:
        raise ValueError("EXACT_ACTUAL_ONLY_UNSATISFIED_RATIO_PREDICATE")


def cpu():
    verify_evidence()
    module = ModuleType("exact_6150_renderer")
    module.__file__ = str(PRIOR)
    exec(compile(exact(PRIOR, PRIOR_SHA), str(PRIOR), "exec"), module.__dict__)
    old = module.cpu()
    if tag(old["SOURCE_FILES.json"])["SHA256"] not in (
            PRIOR_MANIFEST, "afd3db743586a2dbb705a6bc2171572a5845f292d93f83da97af500b1898233f"):
        raise ValueError("EXACT_ACTUAL_6150_CPU_SOURCE")
    pins = {
        "native_route.py": "d12543be60a2af5123cbcfdf4b82fde34df929a5e8aa347bdb18bba058ca346f",
        "lineage.py": "b2379226008eec46611337d185a6538b691eaaf4ab63ac983d10cbfa25b3d253",
        "continuous-plan.json": "12d67618d386b04ac973e59e4580f32e8cb938e77d7322fb2bd5e4c31bf64de7",
        "MODEL_PROCESSOR_FILES.json": "eaab7b89d89e5cbe27391c3601ab36acfa5aa35f8c0ea18f6f1730d5424d228b",
    }
    files = {name: old[name] for name in pins}
    if any(tag(raw)["SHA256"] != pins[name] for name, raw in files.items()):
        raise ValueError("EXACT_EXECUTED_6150_NATIVE_ROUTE_AND_PLAN_BYTES")
    files.update({name: (HERE / name).read_bytes() for name in ("probe.py", "warmup.py")})
    manifest = dict(schema="gemma-vizwiz-native-warmup-CPU-source-v1", files={name:tag(raw) for name, raw in files.items()},
                    original_6150_archive_SHA256=ARCHIVE_SHA, source_read_SHA256=SOURCE_READ_SHA,
                    scheduler_source_read_SHA256=SCHEDULER_READ_SHA, no_training=True)
    files["SOURCE_FILES.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    return files


def overlay():
    verify_evidence()
    observer = exact(BASE, BASE_SHA).decode()
    helper = (HERE / "warmup.py").read_text(encoding="utf-8")
    # Inline the helper in the existing runtime member to avoid expanding the native overlay surface.
    helper = helper[helper.index("import stat"):]
    observer = replace(observer, "class Observer:", "import sys\n\n" + helper + "\n\nclass Observer:")
    observer = replace(observer, 'and args.max_steps == 25 and args.warmup_ratio == .03 and not args.warmup_steps',
                       'and args.max_steps == 25 and args.warmup_ratio == .03')
    observer = replace(observer, '        source(DataLoader, LOADER)',
                       '        from transformers import TrainingArguments\n'
                       '        self.native_warmup = migrated_ratio(args, sys.argv[1:], TrainingArguments)\n'
                       '        source(DataLoader, LOADER)')
    compile(observer, "vizwiz3_runtime_observer.py", "exec")
    return observer.encode()


def write(path, items):
    path.mkdir(mode=0o700)
    for name, raw in items.items():
        with (path / name).open("xb") as stream:
            stream.write(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-out", type=Path, required=True)
    parser.add_argument("--observer-out", type=Path, required=True)
    args = parser.parse_args()
    files, observer = cpu(), overlay()
    write(args.cpu_out, files)
    write(args.observer_out, {"vizwiz3_runtime_observer.py": observer})
    print(json.dumps(dict(CPU_manifest=tag(files["SOURCE_FILES.json"]), CPU_members=len(files)-1,
                          prospective_native_observer=tag(observer), GPU_GO=False), sort_keys=True))


if __name__ == "__main__":
    main()
