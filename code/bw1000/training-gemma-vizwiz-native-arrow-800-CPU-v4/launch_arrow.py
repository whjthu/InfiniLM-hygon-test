"""Submit one qualified eight-rank VizWiz Arrow check with zero accelerator resources."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from vizwiz_provider_launch import PARENT, NODE, PROCESSOR, RESULTS, ROOT, checked_bytes, command
from vizwiz_provider_launch import encode, need, once, validate_parent


MANIFEST = "547d528573d449ba78688fe9eb4630eeb7b144b8f26d6e13c3ddc11b8de6e5de"
PROVIDER_RESULT = "c144d69ce251fd9f5b1d76ca14028ade5f55e422efdf3ccc4874dad565e5d60a"
QUALIFIED = RESULTS / "vizwiz-provider-v4-f755960b733a429688a7ecbbf11f2f51" / "result.json"
VIEW = ROOT / "incoming/gemma-vizwiz-train-only-800-v1/train800-swift.jsonl"
VIEW_PIN = "cebeecad13db010a06f2ae7ef48260c6b26cc5ad42ea4993f6b8a60849ce1ad4"


def launch(request, payload):
    need(os.getuid() == 154459 and re.fullmatch("[0-9a-f]{32}", request), "EXACT_HOST_AND_REQUEST")
    need(set(payload) == {"publication", "sources"} and re.fullmatch("[0-9a-f]{40}", payload["publication"]),
         "EXACT_PUBLISHED_SCOPE")
    need(QUALIFIED.is_file() and not QUALIFIED.is_symlink() and 0 < QUALIFIED.stat().st_size <= 32768,
         "EXACT_PROVIDER_ORIGINAL_FILE")
    prior = QUALIFIED.read_bytes()
    need(sha256(prior).hexdigest() == PROVIDER_RESULT and json.loads(prior)["worker"]["passed"] is True,
         "EXACT_PROVIDER_ORIGINAL_RESULT")
    package = payload["sources"]
    raw = checked_bytes(package["SOURCE_FILES.json"], MANIFEST, 16384)
    manifest = json.loads(raw)["files"]
    expected = {"MODEL_PROCESSOR_FILES.json", "continuous-plan.json", "lineage.py", "native_route.py",
                "probe.py", "sampler_v6.py"}
    need(set(manifest) == expected and set(package) == expected | {"SOURCE_FILES.json"}, "EXACT_PACKAGE_MEMBERS")
    contents = {name: checked_bytes(package[name], pin["SHA256"]) for name, pin in manifest.items()}
    need(all(len(contents[name]) == pin["bytes"] for name, pin in manifest.items()), "EXACT_V4_LENGTH")
    need(VIEW.resolve(strict=True) == VIEW and VIEW.is_file() and VIEW.stat().st_size == 345722
         and sha256(VIEW.read_bytes()).hexdigest() == VIEW_PIN, "EXACT_ORIGINAL_TRAIN_VIEW")
    run = RESULTS / ("vizwiz-arrow-v4-" + request)
    label = "vizwiz-arrow-v4-" + request[:12]
    validate_parent(label)
    run.mkdir(mode=0o700)
    for name in ("v3", "provider"):
        (run / name).mkdir(mode=0o700)
    for name, data in {**contents, "SOURCE_FILES.json": raw}.items():
        once(run / "v3" / name, data)
    argv = command(run, label, request)
    provider_bind = f"{run / 'provider'}:/provider-check:ro"
    argv[argv.index(provider_bind)] = f"{run}:{run}:rw"
    argv[argv.index("--cpus-per-task=2")] = "--cpus-per-task=8"
    argv[argv.index("--mem=8192M")] = "--mem=32768M"
    argv[argv.index("--time=00:02:00")] = "--time=00:05:00"
    image = argv.index(str(ROOT / "containers/dtk26-sandbox-r1"))
    argv[image:image] = ["--bind", f"{VIEW}:{VIEW}:ro"]
    output = run / ("worker-" + request)
    shell = argv[-3]
    start = "exec /usr/bin/python3"
    need(shell.count(start) == 1, "EXACT_PUBLISHED_CONTAINER_WRAPPER")
    argv[-3] = shell.split(start, 1)[0] + (
        'exec /usr/bin/python3 -B /vizwiz-arrow-source/probe.py --request "$1" --parent "$2" --node "$3" '
        '--source-manifest-SHA256 "$4" --output "$5" --scratch "$scratch"\n')
    argv += [PARENT, NODE, MANIFEST, str(output)]
    validate_parent(label)
    once(run / "intent.json", encode(dict(request=request, label=label, epoch=time.time(), node=NODE, parent=PARENT,
         CPU=8, memory_MiB=32768, DCU=0, slurm_seconds=300, planned_occurrences=800, planned_rank_slots=96,
         publication=payload["publication"], manifest_SHA256=MANIFEST, provider_result_SHA256=PROVIDER_RESULT,
         argv_SHA256=sha256(encode(argv)).hexdigest())))
    work = subprocess.run(argv, capture_output=True, timeout=312)
    once(run / "stdout.private", work.stdout)
    once(run / "stderr.private", work.stderr)
    worker_result = output / "result.json"
    summary = {}
    result_pin = None
    if worker_result.is_file() and not worker_result.is_symlink() and 0 < worker_result.stat().st_size <= 64 << 10:
        result_bytes = worker_result.read_bytes()
        parsed = json.loads(result_bytes)
        need(parsed["request"] == request, "EXACT_ORIGINAL_WORKER_RESULT")
        result_pin = sha256(result_bytes).hexdigest()
        for field in ("actual_step", "passed", "planned_occurrences", "planned_ranks", "native_counts",
                      "failure", "actual_model_loaded", "actual_optimizer_updates", "training_ready"):
            if field in parsed:
                summary[field] = parsed[field]
    record = dict(request=request, label=label, rc=work.returncode, worker=summary, worker_SHA256=result_pin,
                  stdout_SHA256=sha256(work.stdout).hexdigest(), stderr_SHA256=sha256(work.stderr).hexdigest())
    once(run / "result.json", encode(record))
    return record


if __name__ == "__main__":
    print(json.dumps(launch(REQUEST, json.load(sys.stdin)), sort_keys=True), flush=True)
