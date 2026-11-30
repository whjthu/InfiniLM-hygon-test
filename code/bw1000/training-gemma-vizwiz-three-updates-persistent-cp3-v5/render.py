"""Render an isolated persistent CP3 successor from the frozen VizWiz v4 package."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BASE = REPO / "local-only/vizwiz-runtime-warmup-overlay-v4-final"
BASE_SHA = "e39d409c9c62d0b8a2ee56b20db6f3118586696243100fc52e94137455bbed6f"
OLD_COMPUTE = "9a89fcff22a5d2a272248f84f6b707c922fac5b2dc67be98778222fcfaca2e60"
OLD_OBSERVER = "4a50356aa3ccf72a624bba9e65f586d99270bb0e4a35f05ae58604e7e6f562dc"
OBSERVER = "vizwiz3_runtime_observer.py"
CALLBACK = "gemma_vizwiz_three_updates.py"
V4_PROBE = "d4acd2c749c44865aa6a46c12286513b"
V4_PROOF = "a2ab6f4d867a9676299f90e0de8eb31189ce13c5726c13e1e6fd5166beb78c6c"


def wire(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def pin(raw):
    return {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}


def exact(path, digest):
    raw = path.read_bytes()
    if pin(raw)["SHA256"] != digest:
        raise ValueError("EXACT_V4_PREDECESSOR: " + path.name)
    return raw


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("EXACT_V5_SOURCE_ANCHOR: " + old[:72])
    return text.replace(old, new, 1)


def callback_source():
    path = HERE.parent / "training-gemma-vizwiz-three-updates-native-v2/bundle.py"
    raw = exact(path, "d56d88d7ab9bdbd3714a1512b977084d354c7c3002bfb312047ac84f6aa0e695")
    original = ModuleType("frozen_vizwiz_callback")
    original.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), original.__dict__)
    base = original.render()[CALLBACK]
    text = base.decode()
    for old, new in (
        ("import rng_fingerprint, rng_values", "import optimizer_fingerprint, rng_fingerprint, rng_values"),
        ("        self.source_index = load_index(config)", "        self.request = config['request']\n        self.source_index = load_index(config)"),
        ("or args.max_steps != 25 or args.save_steps != 10 or args.resume_from_checkpoint):",
         "or args.max_steps != 25 or args.save_steps != 10 or args.resume_from_checkpoint\n"
         "                or args.save_only_model is not False):"),
        ('        self.steps.append(update)', '        update["native_scheduler"] = self.observer.scheduler_owner.observe(step)\n'
         '        self.steps.append(update)'),
        ("            control.should_save = False", "            control.should_save = True"),
        ('    def on_save(self, args, state, control, **kwargs):\n'
         '        raise ValueError("unexpected checkpoint during the three-update VizWiz witness")',
         (HERE / "callback.inc.py").read_text(encoding="utf-8").rstrip()),
        ("or self.saved or (", "or self.saved != [3] or ("),
    ):
        text = once(text, old, new)
    return base, text.encode()


def package():
    proof = json.loads(exact(REPO / "results/bw1000/2026-11-30/training-vizwiz-6161-warmup-v4-production-overlay-cpu.json", V4_PROOF))
    if not (proof["actual"]["passed"] is True and proof["accounting_UTC"][0] == "1103606.6161"
            and proof["actual"]["source_manifest_SHA256"] == OLD_COMPUTE and proof["actual"]["observer_SHA256"] == OLD_OBSERVER
            and proof["preflight_probe_request"] == V4_PROBE and proof["training_ready"] is False):
        raise ValueError("EXACT_V4_SOURCE_ONLY_PROOF")
    manifest = json.loads(exact(BASE / "SOURCE_FILES.json", BASE_SHA))
    files = {name: exact(BASE / name, stamp["SHA256"]) for name, stamp in manifest.items()}
    if any(pin(raw) != manifest[name] for name, raw in files.items()) or len(files) != 17:
        raise ValueError("EXACT_V4_BYTE_CLOSURE")
    callback_base, callback = callback_source()
    observer = files["overlay/" + OBSERVER].decode()
    observer = once(observer, "class Observer:", (HERE / "scheduler.inc.py").read_text(encoding="utf-8").rstrip() + "\n\n\nclass Observer:")
    observer = once(observer, "args.bf16 is True and args.padding_free is False and args.use_logits_to_keep in (True, None)",
                    "args.bf16 is True and args.use_logits_to_keep in (True, None)\n"
                    "             and self.trainer.padding_free is self.trainer.template.padding_free is False")
    observer = once(observer, "        def watching(instance):",
                    "        self.scheduler_owner = NativeSchedulerOwner(self.trainer, self.optimizer, torch)\n\n        def watching(instance):")
    observer = once(observer, '        rates = [float(group["lr"]) for group in optimizer.param_groups]',
                    '        self.scheduler_owner.observe(step-1)\n'
                    '        rates = [float(group["lr"]) for group in optimizer.param_groups]')
    files["overlay/" + OBSERVER], files["overlay/" + CALLBACK] = observer.encode(), callback
    files["read_cp3.py"] = (HERE / "read_cp3.py").read_bytes()
    obs_pin, callback_pin = (pin(files["overlay/" + name]) for name in (OBSERVER, CALLBACK))
    worker = files["compute/worker.py"].decode()
    worker = once(worker, f'OBSERVER_SHA = "{OLD_OBSERVER}"', f'OBSERVER_SHA = "{obs_pin["SHA256"]}"\n'
                  f'CALLBACK_SHA = "{callback_pin["SHA256"]}"')
    worker = once(worker, "            exact_file(path, dict(bytes=13884, SHA256=OBSERVER_SHA))\n        else:",
                  f'            exact_file(path, dict(bytes={obs_pin["bytes"]}, SHA256=OBSERVER_SHA))\n'
                  f'        elif name == "{CALLBACK}":\n'
                  f'            need(pin == {pin(callback_base)!r}, "EXACT_ORIGINAL_FIVE_MEMBER_CALLBACK")\n'
                  f'            exact_file(path, dict(bytes={callback_pin["bytes"]}, SHA256=CALLBACK_SHA))\n'
                  "        else:")
    worker = once(worker, "checkpoint_claimed=False", "checkpoint_claimed=False, planned_native_checkpoint=3")
    # The matching v4 guest proof JSON is left unchanged except the freshly derived source and observer identities.
    files["compute/worker.py"] = worker.encode()
    reducer = files["compute/reduce.py"].decode()
    reducer = once(reducer, '"saved_checkpoints": []}', '"saved_checkpoints": [3]}')
    reducer = once(reducer, 'and len(report["steps"]) == UPDATES',
                   'and report["saved_checkpoints"] == [3] and len(report["steps"]) == UPDATES')
    files["compute/reduce.py"] = reducer.encode()
    compute = json.loads(files["compute/SOURCE_FILES.json"])
    for name in ("worker.py", "reduce.py"):
        compute[name] = pin(files["compute/" + name])
    files["compute/SOURCE_FILES.json"] = wire(compute)
    compute_sha = pin(files["compute/SOURCE_FILES.json"])["SHA256"]
    keeper = files["keeper.py"].decode()
    for old, new in (
        (f'COMPUTE_SHA = "{OLD_COMPUTE}"', f'COMPUTE_SHA = "{compute_sha}"'),
        ('    need({n: p for n, p in manifest.items() if n != "worker.py"} ==\n'
         '         {n: p for n, p in original.items() if n != "worker.py"}, "EXACT_UNCHANGED_NATIVE_COMPANIONS")',
         '    changed = {"worker.py", "reduce.py"}\n'
         '    need({n: p for n, p in manifest.items() if n not in changed} ==\n'
         '         {n: p for n, p in original.items() if n not in changed}\n'
         '         and all(manifest[n] != original[n] for n in changed), "EXACT_V5_NATIVE_COMPANIONS")'),
        (f"OBS_SHA = {OLD_OBSERVER!r}", f'OBS_SHA = {obs_pin["SHA256"]!r}'),
        ("OBS_BYTES = 13884", f'OBS_BYTES = {obs_pin["bytes"]}'),
        (f'OBSERVER = HERE / "overlay/{OBSERVER}"', f'OBSERVER = HERE / "overlay/{OBSERVER}"\n'
         f'CALLBACK = HERE / "overlay/{CALLBACK}"'),
        ('return "gemma-vizwiz-native-three-warmup-v4-" + request[:12]',
         'return "gemma-vizwiz-native-three-persistent-cp3-v5-" + request[:12]'),
        ('"EXACT_FRESH_V4_VIZWIZ_REQUEST_UUID"', '"EXACT_FRESH_V5_VIZWIZ_REQUEST_UUID"'),
        ('"c96ef5de64904da7a94590da15e57ff6"),', f'"c96ef5de64904da7a94590da15e57ff6", "{V4_PROBE}"),'),
        (f'    expected.add("overlay/{OBSERVER}")',
         f'    expected.update(("overlay/{OBSERVER}", "overlay/{CALLBACK}", "read_cp3.py"))'),
        (f'              (OBSERVER, "/vizwiz-framework/vlm/runtime/{OBSERVER}", "ro"),',
         f'              (OBSERVER, "/vizwiz-framework/vlm/runtime/{OBSERVER}", "ro"),\n'
         f'              (CALLBACK, "/vizwiz-framework/vlm/runtime/{CALLBACK}", "ro"),'),
    ):
        keeper = once(keeper, old, new)
    keeper = keeper.replace("vizwiz-warmup-overlay-preflight-", "vizwiz-cp3-overlay-preflight-")
    files["keeper.py"] = keeper.encode()
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    return {**files, "SOURCE_FILES.json": wire({name: pin(raw) for name, raw in files.items()})}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    members = package()
    args.out.mkdir(mode=0o700)
    for name, body in members.items():
        target = args.out / name
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(body)
    print(json.dumps(dict(manifest=pin(members["SOURCE_FILES.json"]), compute=pin(members["compute/SOURCE_FILES.json"]),
                          reader=pin(members["read_cp3.py"]), members=len(members)-1, GPU_GO=False), sort_keys=True))
