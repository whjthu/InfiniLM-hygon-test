"""Derive the CP4 RNG-chain correction from the exact failed-run source."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
BASE_SHA = "a65c4a58432523d7efe052ceaa581270a66ba5f51a93383d8b8c9b86f1ea2c8a"
FAILED_SHA = "0311d42de683bf765efa4b51715b59a866cc018668e6da15f76e716409b7a243"
FAILED = HERE.parents[2] / "results/bw1000/2026-12-01/training-gemma6375-vggt6379-original-terminal-and-clean-post.json"
OBSERVER = "overlay/vizwiz_cp4_observer.py"
CALLBACK = "overlay/gemma_vizwiz_resume4.py"
COMPUTE = "compute/SOURCE_FILES.json"
RNG_EXPECTED = dict(
    root=dict(owner="swift.trainers.mixin.SwiftMixin", lines=[277, 280],
              SHA256="6b6de2e7503ce414cb837961e1355be41a56787ecca502e8570bfcfa36c15ab9"),
    delegate=dict(owner="transformers.trainer.Trainer", lines=[3542, 3585],
                  SHA256="c1a56423fcfcf9cfec6847467ffb2e2c8a9a9e8cc1836b82c87ed0c81e504be0"),
    trainer=dict(owner="swift.trainers.seq2seq_trainer.Seq2SeqTrainer",
                 SHA256="28fe9cb927390ad423add8b98411a90fb2d1c801ead124b354802bdd0779ecf6"))


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def pin(value):
    return dict(bytes=len(value), SHA256=sha256(value).hexdigest())


def wire(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def replace(value, old, new):
    need(value.count(old) == 1, "EXACT_V1_CP4_ANCHOR: " + old[:80])
    return value.replace(old, new, 1)


def verified(prior):
    raw = (prior / "SOURCE_FILES.json").read_bytes()
    need(pin(raw)["SHA256"] == BASE_SHA, "EXACT_IMMUTABLE_V1_CP4_RENDERED_MANIFEST")
    manifest = json.loads(raw)
    files = {name: (prior / name).read_bytes() for name in manifest}
    need(len(files) == 28 and all(pin(body) == manifest[name] for name, body in files.items()),
         "EXACT_IMMUTABLE_V1_CP4_MEMBERS")
    failure = FAILED.read_bytes()
    need(pin(failure)["SHA256"] == FAILED_SHA, "EXACT_ARCHIVED_6375_FAILURE")
    old = json.loads(failure)["Gemma_VizWiz"]
    providers = old["actual_runtime_source"]
    need(old["gpu"][:3] == ["1103606.6375", "FAILED", "2:0"] and old["post"][:3] == ["1103606.6376", "COMPLETED", "0:0"]
         and old["independent_post_clear"] is True and old["failure_tag"] == "EXACT_TRANSFORMERS_CALLABLE_ORIGIN"
         and providers["SwiftMixin._load_rng_state"]["delegates_to_super"] is True
         and all(providers[name]["SHA256"] == RNG_EXPECTED[role]["SHA256"]
                 and providers[name]["lines"] == RNG_EXPECTED[role]["lines"] for name, role in (
                     ("SwiftMixin._load_rng_state", "root"), ("Trainer._load_rng_state", "delegate"))),
         "EXACT_ACTUAL_SWIFT_THEN_HF_RNG_SOURCE")
    return files


def derive(prior):
    files = verified(prior)
    old_observer, old_compute = (pin(files[name])["SHA256"] for name in (OBSERVER, COMPUTE))
    binding = (HERE / "binding_logic.inc.py").read_text(encoding="utf-8")
    files[OBSERVER] += (HERE / "rng_chain.inc.py").read_bytes()
    callback = files[CALLBACK].decode()
    callback = replace(callback, "Observer, bound_source, TRAINER_PATH, TRAINER_SHA", "Observer, qualify_rng_chain")
    callback = replace(callback, "        self.original_rng = self.trainer._load_rng_state\n"
                       "        bound_source(self.original_rng, TRAINER_PATH, TRAINER_SHA, 512 << 10)",
                       "        self.original_rng, rng_chain = qualify_rng_chain(self.trainer)")
    callback = replace(callback, "original_state=live, scheduler=",
                       "original_state=live, rng_chain=rng_chain, scheduler=")
    callback = replace(callback, "            value = self.original_rng(checkpoint)",
                       '            _, current = qualify_rng_chain(self.trainer, expected_hook=self.rng_hook)\n'
                       '            need(current == rng_chain, "EXACT_STABLE_NATIVE_RNG_CHAIN")\n'
                       '            value = self.original_rng(checkpoint)')
    callback = replace(callback, "hash=actual, native_call_returned=True", "hash=actual, native_call_returned=True, rng_chain=rng_chain")
    files[CALLBACK] = callback.encode()

    gate = files["compute/cp4_gate.py"].decode()
    gate = replace(gate, "import inspect\n", "import inspect\nimport json\n")
    gate = replace(gate, "def binding_shape(value, request=None):", "def binding_shape(value, request=None):\n    exact_binding_derivation(value)")
    files["compute/cp4_gate.py"] = (gate + binding).encode()
    worker = files["compute/worker.py"].decode()
    [original_pins] = re.findall(r"(?m)^CP4_PINS = (.+)$", worker)
    pins = ast.literal_eval(original_pins)
    for name in (OBSERVER, CALLBACK):
        pins[Path(name).name] = pin(files[name])
    worker = replace(worker, "CP4_PINS = " + original_pins, "CP4_PINS = " + repr(pins))
    worker = replace(worker, "            skip_pin = cp4_gate.native_accelerate()",
                     '''            skip_pin = cp4_gate.native_accelerate()
            import torch
            from tempfile import TemporaryDirectory
            def deny_init(*_args, **_kwargs):
                raise PermissionError("NO_DEVICE_INIT_OR_MODEL_LOAD_DURING_RNG_MRO_PROBE")
            torch.cuda._lazy_init = deny_init
            torch.load = torch.serialization.load = deny_init
            with TemporaryDirectory(prefix="vizwiz-cp4-mro-", dir="/tmp") as home:
                os.environ.update(HOME=home, HF_HOME=home + "/hf", XDG_CACHE_HOME=home + "/xdg",
                                  MODELSCOPE_CACHE=home + "/ms", TMPDIR=home)
                from vlm.runtime import vizwiz_cp4_observer
                rng_path = RUNTIME / "vizwiz_cp4_observer.py"
                need(Path(vizwiz_cp4_observer.__file__) == rng_path, "EXACT_LIVE_CP4_OBSERVER_MODULE")
                exact_file(rng_path, CP4_PINS[rng_path.name])
                _, rng_chain = vizwiz_cp4_observer.qualify_rng_chain()
            need(not torch.cuda.is_initialized(), "EXACT_MODEL_FREE_ZERO_DEVICE_RNG_MRO")''')
    worker = replace(worker, "accelerate_skip_SHA256=skip_pin, binding_request=", "accelerate_skip_SHA256=skip_pin, rng_chain=rng_chain, binding_request=")
    files["compute/worker.py"] = worker.encode()

    reduced = files["compute/cp4_reduce.py"].decode()
    reduced = replace(reduced, '         and rng["hash"] == expected["RNG"]',
                      '         and rng["hash"] == expected["RNG"]\n'
                      f'         and rng["rng_chain"] == seen["rng_chain"] == {RNG_EXPECTED!r}')
    files["compute/cp4_reduce.py"] = reduced.encode()
    reader = files["read_cp4.py"].decode()
    reader = replace(reader, "from freeze_inputs import CORE", "from cp4_gate import binding_shape\nfrom freeze_inputs import CORE")
    reader = replace(reader, "    binding = read(args.binding, args.binding_sha)",
                     "    binding = binding_shape(read(args.binding, args.binding_sha), args.request)")
    reader = replace(reader, "        expected = binding[\"expected_rank_state\"][rank]",
                     "        expected = binding[\"expected_rank_state\"][rank]\n"
                     f'        need(before["rng_chain"] == native_rng["rng_chain"] == {RNG_EXPECTED!r}, '
                     '"EXACT_INDEPENDENT_RNG_CHAIN_CERTIFICATE")')
    files["read_cp4.py"] = reader.encode()

    files[COMPUTE] = wire({key.split("/", 1)[1]: pin(value) for key, value in files.items()
                           if key.startswith("compute/") and key != COMPUTE})
    keeper = files["keeper.py"].decode()
    keeper = replace(keeper, old_observer, pin(files[OBSERVER])["SHA256"])
    keeper = replace(keeper, old_compute, pin(files[COMPUTE])["SHA256"])
    keeper = replace(keeper, '    request = value["request"]\n    need(UUID.fullmatch(request)',
                     '    exact_binding_derivation(value)\n    request = value["request"]\n    need(UUID.fullmatch(request)')
    keeper = replace(keeper, '"9ce4db7d49844b228f511f863a9c8f5b"), "EXACT_FRESH_CP4_REQUEST_UUID"',
                     '"9ce4db7d49844b228f511f863a9c8f5b", CP4_FAILED_REQUEST), "EXACT_FRESH_CP4_SUCCESSOR_UUID"')
    keeper = replace(keeper, 'int(NUMBERED.fullmatch(row[0])[1]) > 6291 and row[1:4]',
                     'int(NUMBERED.fullmatch(row[0])[1]) > 6376 and row[1:4]')
    keeper = replace(keeper, ' > 6291, "EXACT_LATER_THAN_ORIGINAL_CP3_OWNED_HOLDER"',
                     ' > 6376, "EXACT_OWNED_HOLDER_AFTER_FAILED_6375_AND_CLEAN_6376"')
    keeper = replace(keeper, "binding_request=request, CP3_files=17", f"binding_request=request, rng_chain={RNG_EXPECTED!r}, CP3_files=17")
    files["keeper.py"] = replace(keeper, "def cp4_binding(path, pin, expected_request=None):",
                                 binding + "\n\ndef cp4_binding(path, pin, expected_request=None):").encode()
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    return files


def render(prior, out):
    files = derive(prior)
    manifest = wire({name: pin(raw) for name, raw in files.items()})
    out.mkdir(mode=0o700)
    for name, raw in {**files, "SOURCE_FILES.json": manifest}.items():
        path = out / name
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
    return dict(members=len(files), manifest_SHA256=pin(manifest)["SHA256"], compute_SHA256=pin(files[COMPUTE])["SHA256"],
                GPU_GO=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.prior, args.out), sort_keys=True))
