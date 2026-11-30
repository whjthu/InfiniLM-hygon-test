"""Assemble and qualify the frozen three-update Swift compute entry without a device."""
from base64 import b64decode
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
RESULTS = ROOT / "results"
ORIGINAL = RESULTS / "training-gemma-usgs72-fresh-initial-domain25-v1"
INPUT = RESULTS / "vizwiz-three-updates-input-binding-v1-6072-6073"
COMPUTE_SHA = "7cc9ce5ac8db1fa62905201bd9759cc4706651aef0be8718087fdcec6cce6071"
FRAMEWORK_SHA = "40ed7488227fffc4da0a34353fc711c8720c0ebc407040fc61e748b2a7d24329"
PLUGIN_SHA = "3370822a9e1342abb93772f760521a70db122f1056e5abc05befeef360911796"
PARENT, NODE = "1103606", "f13r1n12"
COLUMNS = "JobIDRaw,JobName%100,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def pin(raw):
    return sha256(raw).hexdigest()


def read(path, limit, expected):
    need(path.is_file() and not path.is_symlink() and path.resolve(strict=True) == path, "EXACT_MOUNT_SOURCE")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    need(len(raw) <= limit and pin(raw) == expected, "EXACT_MOUNT_BYTES")
    return raw


def save(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def encode(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def query(*args):
    return subprocess.check_output(args, text=True, timeout=8, env=dict(os.environ, TZ="UTC", LC_ALL="C"))


def active(label):
    j = dict(word.split("=", 1) for word in query("scontrol", "show", "job", PARENT, "--oneliner").split() if "=" in word)
    need(j.get("JobId") == PARENT and j.get("JobState") == "RUNNING" and j.get("UserId", "").endswith("(154459)")
         and NODE in query("scontrol", "show", "hostnames", j["NodeList"]).splitlines(), "EXACT_PARENT_AND_NODE")
    acct = query("sacct", "-nP", "-j", PARENT, "-S", "now-1day", "-o", COLUMNS)
    need(not any(row.split("|")[1:2] == [label] for row in acct.splitlines()), "EXACT_SCOPE_NO_REPLAY")


def install_framework(stage):
    base = json.loads(read(ORIGINAL / "fresh-framework-files.json", 131072, FRAMEWORK_SHA))["files"]
    plugin = INPUT / "vlm-runtime"
    effects = json.loads(read(plugin / "SOURCE_FILES.json", 8192, PLUGIN_SHA))
    need(len(base) == 396 and len(effects) == 5 and all(Path(n).name == n for n in effects), "EXACT_FRAMEWORK_AND_PLUGINS")
    extra = {"vlm/runtime/" + name: entry for name, entry in effects.items()}
    result = stage / "framework"
    result.mkdir(mode=0o700)
    for name, entry in {**base, **extra}.items():
        path = Path(name)
        need(not path.is_absolute() and ".." not in path.parts and name == path.as_posix(), "EXACT_FRAMEWORK_RELATIVE_NAME")
        source = plugin / path.name if name in extra else ORIGINAL / "framework" / path
        raw = read(source, entry["bytes"], entry["SHA256"])
        need(len(raw) == entry["bytes"], "EXACT_FRAMEWORK_EXTENT")
        target = result / path
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        save(target, raw)
    save(stage / "framework-projection.json", encode(dict(base_files=396, plugin_files=5, total=len({**base, **extra}),
          base_manifest_SHA256=FRAMEWORK_SHA, plugin_manifest_SHA256=PLUGIN_SHA)))
    return result


def run(request, packet):
    need(os.getuid() == 154459 and re.fullmatch("[a-f0-9]{32}", request), "EXACT_PROJECT_UID_AND_REQUEST")
    need(set(packet) == {"publication", "members"} and re.fullmatch("[a-f0-9]{40}", packet["publication"]),
         "EXACT_PUBLISHED_PREFLIGHT")
    source = {name: b64decode(data, validate=True) for name, data in packet["members"].items()}
    manifest = source.pop("SOURCE_FILES.json")
    need(pin(manifest) == COMPUTE_SHA, "EXACT_COMPUTE_MANIFEST")
    members = json.loads(manifest)
    need(set(members) == set(source) and len(source) == 6, "EXACT_SIX_COMPUTE_FILES")
    for name, raw in source.items():
        need(Path(name).name == name and members[name] == {"bytes": len(raw), "SHA256": pin(raw)}, "EXACT_COMPUTE_BYTES")
    label = "vizwiz-gpu-worker-preflight-" + request[:12]
    active(label)
    stage = RESULTS / ("vizwiz-gpu-worker-preflight-" + request)
    stage.mkdir(mode=0o700)
    package = stage / "package"
    package.mkdir(mode=0o700)
    for name, raw in {**source, "SOURCE_FILES.json": manifest}.items():
        save(package / name, raw)
    framework = install_framework(stage)
    mounts = [(package, "/check"), (framework, "/vizwiz-framework"),
              (RESULTS / "training-vlm-swift-offline-runtime-v1", "/swift-runtime"),
              (RESULTS / "training-minicpm-hygon-processor-r2/cpu/runtime-site", "/minicpm-transformers"),
              (Path("/usr/local/hyhal"), "/opt/hyhal")]
    pinned_bindings = [ORIGINAL / name for name in (
        "stage-complete.json", "fresh-framework-files.json", "structural-binding.json", "runtime-binding.json")]
    pinned_bindings += [RESULTS / "training-gemma-original-model-v1/gemma-3-4b-it", INPUT,
                       ROOT / "incoming/gemma-vizwiz-train-only-800-v1/train800-swift.jsonl"]
    binding = json.loads(read(INPUT / "input-binding.json", 16384,
                              "f0c398942d8512e01053fde3a33818a6dba97d9e5c345855069eda3ee89680d5"))
    pinned_bindings.extend(Path(binding["config_fields"][key]) for key in ("vizwiz_native_arrow", "vizwiz_native_index"))
    pinned_bindings.extend(RESULTS / name / "data" for name in (
        "training-gemma-vizwiz-five-native-input-audit-v1", "training-gemma-vizwiz-reviewed-train-native-v1"))
    mounts += [(path, str(path)) for path in pinned_bindings]
    argv = ["srun", "--threads=1", "--jobid=" + PARENT, "--job-name=" + label, "--exact", "--immediate=5",
            "-N1", "-n1", "--nodelist=" + NODE, "--cpus-per-task=4", "--mem=8192M", "--gres=none",
            "--time=00:03:00", "--kill-on-bad-exit=1", "/public/software/apps/apptainer/1.3.4/bin/apptainer",
            "exec", "--contain", "--no-home", "--pwd", "/"]
    for host, guest in mounts:
        need(host.exists() and not host.is_symlink(), "EXACT_CURRENT_READONLY_MOUNT")
        argv.extend(("--bind", f"{host}:{guest}:ro"))
    shell = """set -euo pipefail
umask 077
ulimit -c 0
source /opt/dtk/env.sh
export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/minicpm-transformers:/swift-runtime/site:/vizwiz-framework
exec /usr/bin/python3 -B -u /check/worker.py verify-source --manifest-sha "$1"
"""
    argv.extend((str(ROOT / "containers/dtk26-sandbox-r1"), "/bin/bash", "--noprofile", "--norc",
                 "-c", shell, "preflight", COMPUTE_SHA))
    active(label)
    save(stage / "intent.json", encode(dict(request=request, label=label, node=NODE, parent=PARENT,
         CPU=4, memory_MiB=8192, GPU=0, slurm_seconds=180, manifest_SHA256=COMPUTE_SHA, epoch=time.time(),
         argv_SHA256=pin(encode(argv)), publication=packet["publication"])))
    child = subprocess.run(argv, capture_output=True, timeout=190)
    save(stage / "stdout.private", child.stdout)
    save(stage / "stderr.private", child.stderr)
    try:
        result = json.loads(child.stdout.decode().strip().splitlines()[-1])
    except (UnicodeError, ValueError, IndexError):
        result = None
    receipt = dict(request=request, label=label, rc=child.returncode, worker=result,
                   stdout_SHA256=pin(child.stdout), stderr_SHA256=pin(child.stderr))
    save(stage / "result.json", encode(receipt))
    return receipt


if __name__ == "__main__":
    os.umask(0o077)
    print(json.dumps(run(REQUEST, json.load(sys.stdin)), sort_keys=True), flush=True)
