"""Run the actual Swift/HF scheduler for a model-free, single-process CPU qualification."""
from hashlib import sha256
import json
import os
import re
import subprocess
import sys
import time

from vizwiz_provider_launch import NODE, PARENT, ROOT, RESULTS, checked_bytes, command, encode, need, once, validate_parent


MANIFEST = "90460e11b49c488767eefb76daf7dcdc12fe1479d912dd706e1d834d853eb163"
VIEW = ROOT / "incoming/gemma-vizwiz-train-only-800-v1/train800-swift.jsonl"
VIEW_PIN = "cebeecad13db010a06f2ae7ef48260c6b26cc5ad42ea4993f6b8a60849ce1ad4"


def launch(request, payload):
    need(os.getuid() == 154459 and re.fullmatch("[a-f0-9]{32}", request) and NODE == "f13r1n12"
         and re.fullmatch("[a-f0-9]{40}", payload["publication"]), "EXACT_PUBLISHED_CPU_ROLE")
    label = "vizwiz-native-warmup-cpu-" + request[:12]
    validate_parent(label)
    src = payload["sources"]
    manifest = checked_bytes(src["SOURCE_FILES.json"], MANIFEST, 8192)
    members = json.loads(manifest)["files"]
    need(len(members) == 6 and set(src) == set(members) | {"SOURCE_FILES.json"}, "EXACT_CPU_PACKAGE_ONLY")
    files = {name: checked_bytes(src[name], pin["SHA256"]) for name, pin in members.items()}
    need(all(len(value) == members[name]["bytes"] and re.fullmatch(r"[A-Za-z0-9_.-]+", name)
             and name not in (".", "..") for name, value in files.items()), "EXACT_CPU_PACKAGE_BYTES")
    need(VIEW.resolve(strict=True) == VIEW and VIEW.stat().st_size == 345722 and
         sha256(VIEW.read_bytes()).hexdigest() == VIEW_PIN, "EXACT_ORIGINAL_VIEW")
    run = RESULTS / ("vizwiz-native-warmup-cpu-" + request)
    run.mkdir(mode=0o700)
    for p in ("v3", "provider"):
        (run / p).mkdir(mode=0o700)
    for name, value in {**files, "SOURCE_FILES.json": manifest}.items():
        once(run / "v3" / name, value)
    argv = command(run, label, request)
    argv.insert(2, "--chdir=/")
    argv[argv.index(f"{run / 'provider'}:/provider-check:ro")] = f"{run}:{run}:rw"
    image = argv.index(str(ROOT / "containers/dtk26-sandbox-r1"))
    argv[image:image] = ["--bind", f"{VIEW}:{VIEW}:ro"]
    before, separator, _ = argv[-3].partition("exec /usr/bin/python3")
    need(separator == "exec /usr/bin/python3", "EXACT_CPU_PROVIDER_PROLOGUE")
    argv[-3] = before + ('exec /usr/bin/python3 -B -u /vizwiz-arrow-source/probe.py --request "$1" '
                        '--manifest-sha "$2" --scratch "$scratch" --output "$3"\n')
    target = run / ("worker-" + request)
    argv += [MANIFEST, str(target)]
    validate_parent(label)
    once(run / "intent.json", encode(dict(request=request, label=label, publication=payload["publication"], epoch=time.time(),
         CPU=2, mem_MiB=8192, GPU=0, slurm_seconds=120, manifest_SHA256=MANIFEST, argv_SHA256=sha256(encode(argv)).hexdigest())))
    process = subprocess.run(argv, capture_output=True, timeout=134)
    once(run / "stdout.private", process.stdout)
    once(run / "stderr.private", process.stderr)
    result = dict(request=request, label=label, rc=process.returncode, stdout_SHA256=sha256(process.stdout).hexdigest(),
                  stderr_SHA256=sha256(process.stderr).hexdigest(), worker=None)
    if process.returncode == 0:
        raw = (target / "result.json").read_bytes()
        need(len(raw) <= 16384 and json.loads(raw)["request"] == request, "EXACT_CPU_WORKER_RESULT")
        result.update(worker=json.loads(raw), worker_SHA256=sha256(raw).hexdigest())
    else:
        result["diagnostic_tail"] = process.stderr.decode(errors="replace").splitlines()[-6:]
    once(run / "result.json", encode(result))
    return result


if __name__ == "__main__":
    os.umask(0o077)
    print(json.dumps(launch(REQUEST, json.load(sys.stdin)), sort_keys=True), flush=True)
