"""Bind the two Gemma Hygon TextVQA arms to their original target-side files."""

import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import re
from uuid import uuid4

from run_hygon_bound_payload import document, send
from stage_sdxl_official_text_encoder import LOCAL, REPO, save, transport


NAMESPACE = "gemma-textvqa-val5000-hygon-native-assets-v1"
MEMBERS = {
    "contract.py": ("gemma-textvqa-val5000-adapter-preflight-v1/contract.py",
                    "85268183847c9af8a5a9d444eaf4fe19cd8df19149ffd77d046c3298132752c7"),
    "native.py": ("gemma-textvqa-val5000-adapter-preflight-v1/native.py",
                  "b79997039c21ba1a9ce94bbf6ff5ef088aadeaa0bdd7deb425469dbfcf826afb"),
    "MODEL_FILES.json": ("training-gemma-original-model-v1/MODEL_FILES.json",
                         "5c6875cfe190980cad4315703e8d73dbd1fb803d620ea1f707ba35fe5de30c63"),
    "STRUCTURAL_BINDING.json": ("gemma-usgs-confirmatory96-native-owner-v2/core/STRUCTURAL_BINDING.json",
                                "7bd0b8e46b164ef179ac59a2525322dfb50b6802e3a277c45113a4e9bc6cc8a1"),
}

REMOTE = r"""
from base64 import b64decode
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import stat
import sys

def need(ok, reason):
    if not ok:
        raise ValueError(reason)

def file_identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

def member(path, count, digest=None):
    start = path.lstat()
    need(stat.S_ISREG(start.st_mode) and start.st_size == count
         and path.resolve(strict=True) == path, "original target file extent or path changed")
    if digest is not None:
        hashed = sha256()
        expected = file_identity(start)
        with path.open("rb") as stream:
            need(file_identity(os.fstat(stream.fileno())) == expected, "original file replaced before read")
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                hashed.update(chunk)
            need(file_identity(os.fstat(stream.fileno())) == expected and file_identity(path.stat()) == expected
                 and hashed.hexdigest() == digest, "original target file digest changed")
    return start

def small(path, digest):
    st = path.lstat()
    need(0 < st.st_size <= 2 << 20, "metadata exceeds its read limit")
    member(path, st.st_size, digest)
    raw = path.read_bytes()
    need(len(raw) == st.st_size and sha256(raw).hexdigest() == digest, "metadata changed")
    return raw

def put(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())

def directory_sync(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def timeout(*_):
    raise TimeoutError("Gemma target asset staging budget elapsed")

signal.signal(signal.SIGALRM, timeout)
signal.alarm(100)
project = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
results = project / "results"
domain = results / "training-gemma-usgs72-fresh-initial-domain25-v1"
trained = domain / "continuous/train/checkpoint-25"
initial = domain / "continuous/train/continuous-witness/rank-00/target-fresh-initial.pt"
base = results / "training-gemma-original-model-v1/gemma-3-4b-it"
checkpoint_sha = "897b5aadef83c6c4cdab76d2a3d9a24c83e3eb47c6e97a48e7f71e8e24b3515c"
checkpoint = small(results / "training-gemma-usgs72-continuous25-supervisor-v2/checkpoint-25-files.json", checkpoint_sha)
cp = json.loads(checkpoint)
need(cp["required_members"] == len(cp["files"]) == 14 and cp["step"] == 25
     and cp["request_id"] == "247fa3682a114542ac3640fbc726aaae", "original CP25 identity differs")

swift = results / "training-vlm-swift-offline-runtime-v1/site/swift"
providers = {
    "get_model_processor": ("model/register.py", "513778a52e9ade5cd2c92babd0b84c0192334928e242d332ec32c179489e4b41"),
    "get_template": ("template/register.py", "e94027d4d5e59e96de7f9b6a3db4a8fed43ad1d2c567d6bc7cac57620facf2a0"),
    "TransformersEngine": ("infer_engine/transformers_engine.py", "b1c229267347569f63bc2afd0e263c2d0d919535e596db454e05b8f825493dbb"),
    "AdapterRequest": ("infer_engine/utils.py", "5aa9dc2376402d4d6a0167c5f1253a6cd085e10b157a0f3f5a7b72c0f8607644"),
}
for symbol, (rel, pin) in providers.items():
    tree = ast.parse(small(swift / rel, pin))
    need(any(getattr(node, "name", None) == symbol for node in tree.body),
         "named provider missing in frozen source")

packet = json.load(sys.stdin)
need(isinstance(packet, dict) and set(packet) == set(PINS), "exact source-only packet required")
data = {name: b64decode(value, validate=True) for name, value in packet.items()}
need(all(0 < len(raw) <= 2 << 20 and sha256(raw).hexdigest() == PINS[name]
         for name, raw in data.items()), "provided source bytes differ")
model = json.loads(data["MODEL_FILES.json"])["files"]
need(len(model) == 16 and all(Path(name).name == name for name in model), "model member list changed")
for name, pin in model.items():
    member(base / name, pin["bytes"])

input_path = project / "incoming/gemma-textvqa-val5000-native-input-e03a9c3516e1-v1/input-plan.json"
input_pin = "81da00c3ed1973123c97ff6025110fee8bf6cc5db28c3da496c897faae6642b9"
small(input_path, input_pin)
out = project / "incoming" / NAMESPACE
tmp = out.with_name(out.name + ".incomplete")
need(not os.path.lexists(out) and not os.path.lexists(tmp) and out.parent.resolve(strict=True) == out.parent,
     "original stage exists or path differs; reconcile")
tmp.mkdir(mode=0o700)
(tmp / "initial").mkdir(mode=0o700)
initial_pin = (119382791, "da110892d3f9cac70993d14e8ea1dfb39bae64631b08051007a276f94e067de7")
config = trained / "adapter_config.json"
config_pin = cp["files"][config.name]
need(config_pin["SHA256"] == "3453c728728e4eefb7704b62a4e727278f4ebdf9a94f98b67ba146c8be9a16bc",
     "original Hygon config changed")
for src, size, sha in ((initial, *initial_pin), (config, config_pin["bytes"], config_pin["SHA256"])):
    before = member(src, size, sha)
    link = tmp / "initial" / src.name
    os.link(src, link)
    paired = link.stat()
    need((paired.st_dev, paired.st_ino, paired.st_size, paired.st_mtime_ns)
         == (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns),
         "staged initial arm is not the verified original inode")
trained_pin = cp["files"]["adapter_model.safetensors"]
member(trained / "adapter_model.safetensors", trained_pin["bytes"], trained_pin["SHA256"])

for name, raw in data.items():
    put(tmp / name, raw)
put(tmp / "checkpoint-25-files.json", checkpoint)
summary = dict(request=REQUEST, namespace=NAMESPACE, planned_arms=["Hygon", "Hygon_before"],
               input_plan_SHA256=input_pin, checkpoint_SHA256=checkpoint_sha,
               source_and_manifest_SHA256=PINS,
               provider_source_SHA256={key: value[1] for key, value in providers.items()},
               model_members_with_verified_extent=len(model), initial_original_link_count=2,
               trained_adapter_rehashed_bytes=trained_pin["bytes"], initial_adapter_rehashed_bytes=initial_pin[0],
               weights_egress_bytes=0, native_imports=0, GPU_steps=0, model_loads=0, scored=0)
put(tmp / "receipt.json", (json.dumps(summary, sort_keys=True) + "\n").encode())
directory_sync(tmp / "initial")
directory_sync(tmp)
tmp.rename(out)
directory_sync(out.parent)
signal.alarm(0)
print(json.dumps(summary, sort_keys=True), flush=True)
"""


def prepare(request):
    packet = {}
    for name, (rel, pin) in MEMBERS.items():
        raw = (REPO / "code/bw1000" / rel).read_bytes()
        if not 0 < len(raw) <= 2 << 20 or sha256(raw).hexdigest() != pin:
            raise ValueError(f"Frozen public member differs: {name}")
        packet[name] = b64encode(raw).decode("ascii")
    pins = {name: value[1] for name, value in MEMBERS.items()}
    source = f"REQUEST={request!r}\nNAMESPACE={NAMESPACE!r}\nPINS={pins!r}\n" + REMOTE
    compile(source, "<Gemma target asset binding>", "exec")
    return source, document(packet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publication", required=True)
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.publication):
        parser.error("expected exact source publication")
    request = uuid4().hex
    source, packet = prepare(request)
    journal = LOCAL / f"{NAMESPACE}-{request}"
    journal.mkdir()
    save(journal / "intent.json", document(dict(request=request, publication=args.publication, namespace=NAMESPACE)))
    result = send(transport(), request=request, program=source, data=packet,
                  send_token=journal / "send.json", authority_seconds=22, outcome_seconds=120)
    save(journal / "transport.json", document(result))
    reply = result.get("response")
    if (result["remote_outcome"] != "RESPONSE_OBSERVED" or not isinstance(reply, dict)
            or (reply.get("request"), reply.get("namespace")) != (request, NAMESPACE)):
        raise RuntimeError(f"{request} requires reconciliation with the original target namespace")
    print(json.dumps(reply, sort_keys=True))


if __name__ == "__main__":
    main()
