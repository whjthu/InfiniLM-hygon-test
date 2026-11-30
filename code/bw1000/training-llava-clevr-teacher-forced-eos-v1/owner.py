"""Reuse the qualified Slurm owner and independently verify the EOS comparison ledger."""

import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from types import ModuleType


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
PRIOR = ROOT / "incoming/llava-clevr-format-dev16-v1-379721919d59-stage/host.py"
PRIOR_SHA = "4165824dedfc949614765f81cfb0a5bf2a8f345f719a21a62c14fedd438f16e8"
WORKER_SHA = "721c10f1cd3ecdaaa12d815f8b53d8adc2dd40e76c0a26c5214183c7e87b8971"
BINDING = "d00032b2f0e5eced239d87b2d3f3164c43f369bc3796b0a1180913f3a8950b8b"
AUDIT = "232a63a0e214e0994a040954aedb69b2707022f88b580993b378381a8188123e"

ASSETS = '''TRAINING = ROOT / "incoming/training-llava-clevr-native64-cpu-v1-d14768cf8bac"
AUDIT_RESULT = RESULTS / "llava-eos-label-boundary-08f642ad6cf4/run/result.json"
'''

STAGED = '''def staged(request, expected=None):
    target = stage_dir(request)
    raw = read(target / "stage.json", expected, 16 << 10)
    marker = json.loads(raw)
    need(marker == dict(request=request, host_SHA256=marker.get("host_SHA256"),
         worker_SHA256=FORMAT_WORKER_SHA, requests_SHA256=REQUESTS, images_SHA256=IMAGES, GPU_GO=False)
         and HEX.fullmatch(marker["host_SHA256"] or ""), "EXACT_EOS_RANK_STAGE")
    read(target / "host.py", marker["host_SHA256"], 128 << 10)
    read(target / "worker.py", FORMAT_WORKER_SHA, 64 << 10)
    read(TRAINING / "source/INPUTS.json", REQUESTS, 16 << 10)
    read(AUDIT_RESULT, IMAGES, 64 << 10)
    source_dir(ORIGINAL_STAGE / "native", NATIVE_MANIFEST, NATIVE_SOURCE, NATIVE_WORKER)
    read(ORIGINAL_STAGE / "native/llava_clevr_cp25_reload.py", RELOAD, 48 << 10)
    cache_proof(ORIGINAL_STAGE / "cache-proof.json")
    return target, marker, sha256(raw).hexdigest()
'''

REPORT = '''    from math import isfinite
    from statistics import median

    folder = work / "eval/once"
    if not (folder / "result.json").is_file():
        return result
    raw = read(folder / "result.json", limit=64 << 10)
    parsed = json.loads(raw)
    need(parsed["request"] == request and parsed["planned"] == 128
         and parsed["optimizer_updates"] == parsed["heldout_rows"] == parsed["generation_calls"] == 0,
         "TEACHER_FORCED_RESULT_IDENTITY")
    if roles["gpu"] is not None:
        need(parsed["step"] == roles["gpu"][0], "TEACHER_FORCED_GPU_IDENTITY")
    names = {f"{arm}-{ordinal:02d}.json": (arm, ordinal) for arm in ("base", "cp25") for ordinal in range(1, 65)}
    pins = parsed["cells_SHA256"]
    need(set(pins) <= set(names) and len(pins) == parsed["observed"] == 128 - parsed["missing"],
         "EXACT_TEACHER_FORCED_DENOMINATOR")
    cells = {}
    for name, pin in pins.items():
        need(HEX.fullmatch(pin) is not None, "EXACT_TEACHER_FORCED_CELL_SHA")
        cell = json.loads(read(folder / name, pin, 4096))
        arm, ordinal = names[name]
        lo, hi, vocabulary = (cell[k] for k in ("eos_rank_lower", "eos_rank_upper", "vocabulary_size"))
        count, matched = (cell[k] for k in ("caption_tokens", "caption_argmax_matches"))
        need((cell["arm"], cell["ordinal"]) == (arm, ordinal)
             and all(type(x) is int for x in (lo, hi, vocabulary, count, matched))
             and 1 <= lo <= hi <= vocabulary and 0 <= matched <= count <= 4096 and count > 0
             and type(cell["eos_is_argmax"]) is bool
             and (not cell["eos_is_argmax"] or lo == 1)
             and isfinite(cell["eos_log_probability"]) and cell["eos_log_probability"] <= 0
             and isfinite(cell["caption_mean_nll"]) and cell["caption_mean_nll"] >= 0,
             "EXACT_FINITE_TEACHER_FORCED_CELL")
        cells[arm, ordinal] = cell
    pairs = [(cells["base", i], cells["cp25", i]) for i in range(1, 65)
             if ("base", i) in cells and ("cp25", i) in cells]
    need(all(a["caption_tokens"] == b["caption_tokens"] and a["vocabulary_size"] == b["vocabulary_size"]
             for a, b in pairs), "PAIRED_VOCABULARY_AND_CAPTION_WORK")
    stats = None
    if pairs:
        stats = dict(
            paired_rows=len(pairs),
            eos_rank_range_median={arm: [median(row[k] for row in values) for k in ("eos_rank_lower", "eos_rank_upper")]
                                   for arm, values in zip(("base", "cp25"), zip(*pairs))},
            median_CP25_minus_base_EOS_log_probability=median(b["eos_log_probability"]-a["eos_log_probability"]
                                                             for a, b in pairs),
            median_CP25_minus_base_caption_NLL=median(b["caption_mean_nll"]-a["caption_mean_nll"] for a, b in pairs),
            eos_argmax_count={arm: sum(row["eos_is_argmax"] for row in values)
                              for arm, values in zip(("base", "cp25"), zip(*pairs))},
        )
    native = parsed["native_verification"]
    counters = dict(step=roles["gpu"][0] if roles["gpu"] else None, model_loads=1, actual_forward_calls=128,
                    adapter_tensors_verified=504, paired_native_inputs=64)
    base = native.get("base_diagnostic") or {}
    predicates = base.get("predicates") or {}
    result.update(sealed=True, seal_SHA256=sha256(raw).hexdigest(), observed=len(cells),
                  missing=parsed["missing"], native_verification=native, paired_metrics=stats,
                  worker_failure=parsed["failure"])
    result["diagnostic_GO"] = (result["cleanup_verified"] and gpu is not None and gpu[2:4] == ["COMPLETED", "0:0"]
                               and parsed["completed"] is True and len(pairs) == 64
                               and {key: native.get(key) for key in counters} == counters
                               and bool(predicates) and all(value is True for value in predicates.values()))
    return result
'''


def replace_once(source, original, update):
    if source.count(original) != 1:
        raise ValueError("exact qualified controller anchor changed")
    return source.replace(original, update, 1)


def edit_function(source, name, update):
    node, = [x for x in ast.parse(source).body if isinstance(x, ast.FunctionDef) and x.name == name]
    lines = source.splitlines(keepends=True)
    first, last = node.lineno - 1, node.end_lineno
    return "".join(lines[:first]) + update("".join(lines[first:last])) + "".join(lines[last:])


def derive(prior):
    if sha256(prior).hexdigest() != PRIOR_SHA:
        raise ValueError("exact successful development controller required")
    code = prior.decode("utf8")
    code = replace_once(code, 'RESULTS = ROOT / "results"\n', 'RESULTS = ROOT / "results"\n' + ASSETS)
    for key, pin in (("REQUESTS", BINDING), ("IMAGES", AUDIT), ("FORMAT_WORKER_SHA", WORKER_SHA)):
        line, = [item for item in code.splitlines() if item.startswith(key + " = ")]
        code = replace_once(code, line, f'{key} = "{pin}"')
    code = replace_once(code, 'return "llava-clevr-format-dev16-v1-" + request[:12]',
                        'return "llava-clevr-teacher-forced-eos-v1-" + request[:12]')
    code = edit_function(code, "staged", lambda _: STAGED)
    code = replace_once(code, '(FORMAT_INPUT, "/format-input", "ro"), (FORMAT_WORKER, "/format-worker", "ro"),',
                        '(TRAINING / "input", "/clevr-train", "ro"), (target, "/rank-worker", "ro"),\n'
                        '            (TRAINING / "source/INPUTS.json", "/rank-inputs.json", "ro"),\n'
                        '            (AUDIT_RESULT, "/rank-audit.json", "ro"),')
    code = replace_once(code, '"/format-worker/worker.py", "--native-source", "/native-v4", "--eos-source", "/eos-diag",\n'
                        '            "--input", "/format-input",',
                        '"/rank-worker/worker.py", "--native-source", "/native-v4",\n'
                        '            "--input", "/clevr-train", "--train-binding", "/rank-inputs.json", "--audit", "/rank-audit.json",')
    code = replace_once(code, 'b"/format-worker/worker.py" in argv', 'b"/rank-worker/worker.py" in argv')
    code = edit_function(code, "observe", lambda old: old.split('    folder = work / "eval/once"', 1)[0] + REPORT)
    code = replace_once(code, "planned=64, accounting=", "planned=128, accounting=")
    code = replace_once(code, "planned=64, diagnostic_GO=False, known_gpu_step",
                        "planned=128, diagnostic_GO=False, known_gpu_step")
    ast.parse(code, feature_version=(3, 10))
    return code.encode("utf8")


def stage(request, worker):
    if os.geteuid() != 154459 or not re.fullmatch(r"[a-f0-9]{32}", request):
        raise ValueError("expected exact target authority and request")
    raw = worker.read_bytes()
    if sha256(raw).hexdigest() != WORKER_SHA:
        raise ValueError("exact published measurement worker required")
    if PRIOR.resolve(strict=True) != PRIOR or PRIOR.stat().st_size > 128 << 10:
        raise ValueError("canonical prior controller required")
    host = derive(PRIOR.read_bytes())
    module = ModuleType("teacher_forced_eos_owner")
    module.__file__ = str(PRIOR)
    exec(compile(host, module.__file__, "exec"), vars(module))
    target = module.stage_dir(request)
    marker = dict(request=request, host_SHA256=sha256(host).hexdigest(), worker_SHA256=WORKER_SHA,
                  requests_SHA256=BINDING, images_SHA256=AUDIT, GPU_GO=False)
    os.umask(0o077)
    target.mkdir(mode=0o700)
    module.put(target / "host.py", host)
    module.put(target / "worker.py", raw)
    pin = module.put(target / "stage.json", module.wire(marker))
    if module.staged(request, pin) != (target, marker, pin):
        raise ValueError("independent teacher-forced staging readback differs")
    return dict(marker, stage_SHA256=pin, stage_path=str(target), Slurm_steps=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--worker", required=True, type=Path)
    arguments = parser.parse_args()
    print(json.dumps(stage(arguments.request, arguments.worker), sort_keys=True), flush=True)
