"""Derive the bounded single-DCU owner for the 64-cell development workload."""

import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from types import ModuleType


PRIOR_SHA = "593dbd5521e9ae829343df6d83134de086c4a5ea6d7628f46d4059910f7bf4c4"
WORKER_SHA = "1036893dd1483e9a06ffc016adce03f09d43005d9fd12446cfa853ee58c506bc"
WORKER_STAGE = "llava-clevr-format-worker-v1-" + WORKER_SHA[:12]
REQUESTS = "b41f1523d11f66de263cc5c4b5e38c5346731ef1da8b71e4369541205394a26f"
IMAGES = "b84349c5c2b85325cddada01a2cd75647b9497100744eb38bac0065399966834"
INPUT_SCOPE = "cb3225ac2ee3e33a87c12b811f26446fa71c5b5d26d9fc454ff7dc4e90f41d16"
ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
PRIOR = ROOT / "incoming/llava-clevr-eos-runtime-v1-a813eefbc0a6-stage/host.py"


STAGED = '''    stage_path = stage_dir(request)
    raw = read(stage_path / "stage.json", expected, 16 << 10)
    row = json.loads(raw)
    need(row == dict(request=request, host_SHA256=row.get("host_SHA256"), worker_SHA256=FORMAT_WORKER_SHA,
                    requests_SHA256=REQUESTS, images_SHA256=IMAGES, input_scope_SHA256=FORMAT_SCOPE, GPU_GO=False),
         "EXACT_FORMAT_STAGE")
    need(type(row["host_SHA256"]) is str and HEX.fullmatch(row["host_SHA256"]), "EXACT_FORMAT_OWNER_PIN")
    read(stage_path / "host.py", row["host_SHA256"], 128 << 10)
    read(FORMAT_WORKER / "worker.py", FORMAT_WORKER_SHA, 64 << 10)
    read(FORMAT_INPUT / "SCOPE.json", FORMAT_SCOPE, 16 << 10)
    read(FORMAT_INPUT / "requests.jsonl", REQUESTS, 48 << 10)
    read(FORMAT_INPUT / "IMAGES.json", IMAGES, 32 << 10)
    stage_worker = json.loads(read(FORMAT_INPUT / "TARGET_STAGE.json", limit=16 << 10))
    need((stage_worker["scope_SHA256"], stage_worker["planned"], stage_worker["reference_members"]) ==
         (FORMAT_SCOPE, 64, 0), "EXACT_DEV_INPUT_STAGE_IDENTITY")
    source_dir(ORIGINAL_STAGE / "native", NATIVE_MANIFEST, NATIVE_SOURCE, NATIVE_WORKER)
    read(ORIGINAL_STAGE / "native/llava_clevr_cp25_reload.py", RELOAD)
    cache_proof(ORIGINAL_STAGE / "cache-proof.json")
    read(EOS_WORKER / "SOURCE_FILES.json", EOS_MANIFEST, 16 << 10)
    return stage_path, row, sha256(raw).hexdigest()
'''

REPORT = '''    folder = work / "eval/once"
    if not (folder / "result.json").is_file():
        return result
    raw = read(folder / "result.json", limit=128 << 10)
    parsed = json.loads(raw)
    counts = parsed["counts"]
    classes = {"planned", "eos", "stop", "cap", "missing", "error"}
    keys = {f"{weight}.{prompt}" for weight in ("base", "cp25") for prompt in ("original", "compact")}
    need(set(counts) == keys and parsed["planned"] == 64 and
         all(set(v) == classes and v["planned"] == sum(v[k] for k in classes - {"planned"}) == 16
             and all(type(n) is int and n >= 0 for n in v.values()) for v in counts.values()),
         "EXACT_PROSPECTIVE_DEVELOPMENT_DENOMINATOR")
    need(parsed["request"] == request and
         parsed["labels_opened"] == parsed["scored_samples"] == parsed["training_updates"] == 0 and
         parsed["observed"] == 64 - sum(v["missing"] for v in counts.values()), "EXACT_ANSWERLESS_FORMAT_RESULT")
    if roles["gpu"] is not None:
        need(parsed["step"] == roles["gpu"][0], "EXACT_FORMAT_GPU_STEP")
    traces = parsed["traces_SHA256"]
    names = {f"{weight}-{i:02d}.json" for weight in ("base", "cp25") for i in range(32)}
    need(set(traces) <= names and len(traces) == parsed["observed"] and
         all(HEX.fullmatch(pin) for pin in traces.values()), "EXACT_PRIVATE_FORMAT_TRACE_ROSTER")
    for name, pin in traces.items():
        read(folder / name, pin, 32 << 10)
    ledger_bytes = parsed["private_prediction_bytes"]
    if ledger_bytes:
        ledger = read(folder / "predictions.private.jsonl", parsed["private_prediction_SHA256"], 1 << 20)
        need(len(ledger) == ledger_bytes and len(ledger.splitlines()) == parsed["observed"], "EXACT_PRIVATE_FORMAT_LEDGER")
    else:
        need(parsed["observed"] == 0 and (folder / "predictions.private.jsonl").stat().st_size == 0,
             "EXACT_EMPTY_PRIVATE_FORMAT_LEDGER")
    native = parsed["native_verification"]
    verified = {k: native[k] for k in ("model_loads", "actual_generate_calls", "adapter_tensors_verified",
                                       "paired_equal_native_inputs")}
    result.update(sealed=True, seal_SHA256=sha256(raw).hexdigest(), counts=counts, native_verification=verified,
                  private_prediction_SHA256=parsed["private_prediction_SHA256"], private_prediction_bytes=ledger_bytes,
                  observed=parsed["observed"], worker_failure=parsed["failure"])
    result["diagnostic_GO"] = (result["cleanup_verified"] and gpu is not None and gpu[2:4] == ["COMPLETED", "0:0"]
                               and parsed["completed"] is True and parsed["observed"] == 64
                               and verified == dict(model_loads=1, actual_generate_calls=64,
                                                   adapter_tensors_verified=504, paired_equal_native_inputs=32)
                               and all(v["error"] == v["missing"] == 0 for v in counts.values()))
    return result
'''


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError("exact preceding owner anchor missing")
    return text.replace(before, after, 1)


def edit_function(text, name, edit):
    node, = [x for x in ast.parse(text).body if isinstance(x, ast.FunctionDef) and x.name == name]
    lines = text.splitlines(keepends=True)
    start, end = node.lineno - 1, node.end_lineno
    return "".join(lines[:start]) + edit("".join(lines[start:end])) + "".join(lines[end:])


def derive(raw):
    if sha256(raw).hexdigest() != PRIOR_SHA:
        raise ValueError("exact original EOS owner bytes are required")
    code = raw.decode("utf-8")
    placement = (f'FORMAT_WORKER = ROOT / "incoming/{WORKER_STAGE}"\n'
                 f'FORMAT_INPUT = ROOT / "incoming/llava-clevr-format-development-v1-{REQUESTS[:12]}"\n'
                 f'FORMAT_WORKER_SHA = "{WORKER_SHA}"\nFORMAT_SCOPE = "{INPUT_SCOPE}"\n')
    code = replace_once(code, 'RESULTS = ROOT / "results"\n', 'RESULTS = ROOT / "results"\n' + placement)
    for key, pin in {"REQUESTS":REQUESTS,"IMAGES":IMAGES}.items():
        line, = [s for s in code.splitlines() if s.startswith(key + " = ")]
        code = replace_once(code, line, f'{key} = "{pin}"')
    code = replace_once(code, 'return "llava-clevr-eos-runtime-v1-" + request[:12]',
                          'return "llava-clevr-format-dev16-v1-" + request[:12]')
    code = edit_function(code,"staged",lambda _: "def staged(request, expected=None):\n" + STAGED)
    code = replace_once(code,'(target / "exposed", "/exposed", "ro"),',
                        '(FORMAT_INPUT, "/format-input", "ro"), (FORMAT_WORKER, "/format-worker", "ro"),')
    code = replace_once(code,'"/eos-diag/run_once.py", "--native-source", "/native-v4", "--input", "/exposed",',
                        '"/format-worker/worker.py", "--native-source", "/native-v4", "--eos-source", "/eos-diag",\n'
                        '            "--input", "/format-input",')
    code = replace_once(code,'b"/eos-diag/run_once.py" in argv','b"/format-worker/worker.py" in argv')
    code = edit_function(code, "observe", lambda original: original.split('    folder = work / "eval/once"', 1)[0] + REPORT)
    code = code.replace("planned=2", "planned=64")
    code = replace_once(code, "        report = observe(request, old)\n",
         "        report = observe(request, old)\n"
         "        until_sealed = min(auth['deadline'], time.time() + 12)\n"
         "        while report['cleanup_verified'] and not report['sealed'] and time.time() < until_sealed:\n"
         "            time.sleep(.5)\n"
         "            report = observe(request, old)\n")
    ast.parse(code, feature_version=(3, 10))
    return code.encode("utf-8")


def stage(request):
    if os.geteuid() != 154459 or not re.fullmatch(r"[a-f0-9]{32}",request):
        raise ValueError("exact development stage authority required")
    if PRIOR.resolve(strict=True) != PRIOR or PRIOR.stat().st_size > 128 << 10:
        raise ValueError("canonical preceding owner required")
    controller = derive(PRIOR.read_bytes())
    module = ModuleType("verified_format_owner")
    module.__file__ = str(PRIOR)
    exec(compile(controller, module.__file__, "exec"), vars(module))
    target = module.stage_dir(request)
    marker = dict(request=request, host_SHA256=sha256(controller).hexdigest(), worker_SHA256=WORKER_SHA,
                  requests_SHA256=REQUESTS, images_SHA256=IMAGES, input_scope_SHA256=INPUT_SCOPE, GPU_GO=False)
    os.umask(0o077)
    target.mkdir(mode=0o700)
    module.put(target / "host.py", controller)
    pin = module.put(target / "stage.json", module.wire(marker))
    if module.staged(request, pin) != (target, marker, pin):
        raise ValueError("independent development stage readback differs")
    return dict(marker, stage_SHA256=pin, stage_path=str(target), Slurm_steps=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    print(json.dumps(stage(parser.parse_args().request), sort_keys=True), flush=True)
