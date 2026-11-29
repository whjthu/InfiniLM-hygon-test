"""Run the frozen 64-cell LLaVA prompt comparison through the qualified native caller."""

import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import stat
import sys
import time
from types import ModuleType


PINS = {
    "eos_contract.py": "ccce66c83d2ef5faa6bfc521a4d6a78905175a037fffde5adde9f75154b75e06",
    "run_once.py": "035c808137958d00401eafb0c0b4b259bde1080baf2a40f02210af1d5c011a84",
}
REQUESTS = "b41f1523d11f66de263cc5c4b5e38c5346731ef1da8b71e4369541205394a26f"
IMAGES = "b84349c5c2b85325cddada01a2cd75647b9497100744eb38bac0065399966834"
SCOPE = "cb3225ac2ee3e33a87c12b811f26446fa71c5b5d26d9fc454ff7dc4e90f41d16"
VARIANTS = ("original", "compact")
WEIGHTS = ("base", "cp25")
GENERATION_OUTCOMES = {"EOS_STOP_CONFIRMED": "eos", "OTHER_NATIVE_STOP": "stop", "CAP_WITHOUT_EOS": "cap"}


def require(condition, code):
    if not condition:
        raise ValueError(code)


def read(path, size, expected):
    require(path.is_absolute() and path.resolve(strict=True) == path and stat.S_ISREG(path.lstat().st_mode),
            "CANONICAL_INPUT_FILE_REQUIRED")
    with path.open("rb") as stream:
        raw = stream.read(size + 1)
    require(0 < len(raw) <= size and sha256(raw).hexdigest() == expected, "FROZEN_INPUT_PIN_CHANGED")
    return raw


def read_inputs(root):
    require(root.is_absolute() and root.resolve(strict=True) == root, "CANONICAL_FORMAT_ROOT")
    files = {p.name for p in root.iterdir()}
    require(files in ({"requests.jsonl", "IMAGES.json", "SCOPE.json", "images"},
                      {"requests.jsonl", "IMAGES.json", "SCOPE.json", "TARGET_STAGE.json", "images"}),
            "ANSWERLESS_FORMAT_STAGE_REQUIRED")
    scope = json.loads(read(root / "SCOPE.json", 16 << 10, SCOPE))
    require(scope["requests_SHA256"] == REQUESTS and scope["images_SHA256"] == IMAGES
            and scope["planned_generations"] == 64 and scope["image_count"] == 16
            and scope["heldout_labels_opened"] == 0 and scope["ordered_weight_arms"] == list(WEIGHTS)
            and scope["greedy"] is True and scope["max_new_tokens"] == 128, "EXACT_FORMAT_DEVELOPMENT_SCOPE")
    source = [json.loads(line) for line in read(root / "requests.jsonl", 48 << 10, REQUESTS).splitlines()]
    images = json.loads(read(root / "IMAGES.json", 32 << 10, IMAGES))
    require(len(source) == 32 and len(images) == len({row["SHA256"] for row in images}) == 16,
            "EXACT_IMAGE_AND_PROMPT_DENOMINATORS")
    require({p.name for p in (root / "images").iterdir()} == {f"{i:02d}.png" for i in range(16)},
            "EXACT_NO_EXTRA_IMAGE_MEMBERS")
    for pair, item in enumerate(images):
        required = f"images/{pair:02d}.png"
        require(item["pair"] == pair and item["file"] == required and 0 < item["bytes"] <= 2 << 20,
                "EXACT_IMAGE_PAIR_BINDING")
        raw = read(root / required, item["bytes"], item["SHA256"])
        require(len(raw) == item["bytes"] and raw[:8] == b"\x89PNG\r\n\x1a\n", "EXACT_PNG_EXTENT")
        order = VARIANTS if pair % 2 == 0 else tuple(reversed(VARIANTS))
        for j, variant in enumerate(order):
            slot = 2 * pair + j
            row = source[slot]
            require(set(row) == {"pair", "variant", "images", "messages"}
                    and row["pair"] == pair and row["variant"] == variant and row["images"] == [required]
                    and len(row["messages"]) == 1 and set(row["messages"][0]) == {"role", "content"}
                    and row["messages"][0]["role"] == "user", "EXACT_COUNTERBALANCED_SINGLE_PROMPT")
    return [dict(row, slot=i) for i, row in enumerate(source)]


def bind_verified_eos(folder):
    require(os.statvfs(folder).f_flag & os.ST_RDONLY, "EXACT_EOS_MODULE_READ_ONLY_MOUNT")
    modules = {}
    for filename, pin in PINS.items():
        name = filename[:-3]
        require(name not in sys.modules, "UNSHADOWED_EOS_MODULE")
        path = folder / filename
        raw = read(path, 32 << 10, pin)
        module = ModuleType(name)
        module.__file__ = str(path)
        sys.modules[name] = modules[name] = module
        exec(compile(raw, str(path), "exec"), module.__dict__)
    return modules["run_once"]


def wrap_source(old):
    """Keep the validated trace and persist response text only in the private worker directory."""
    anchor = '                    row.update(trace.finish(current["ids"], choice.finish_reason))\n'
    require(old.count(anchor) == 1, "EXACT_ONE_TRACE_RESULT_BOUNDARY")
    code = old.replace(anchor, anchor + '                    row["text"] = choice.message.content\n', 1)
    ast.parse(code, feature_version=(3, 10))
    return code


def bind(args, prompts):
    eos = bind_verified_eos(args.eos_source)
    frozen = eos.derive
    eos.derive = lambda source: wrap_source(frozen(source))
    try:
        native, contract = eos.bind(args.native_source)
    finally:
        eos.derive = frozen

    def input_closure(config):
        for member in ("images", "requests.jsonl", "IMAGES.json", "SCOPE.json"):
            native.readonly(config.input / member)
        readback = read_inputs(config.input)
        require(readback == prompts, "ACTUAL_FORMAT_INPUT_CHANGED")
        return readback

    def persist(folder, row):
        arm, slot = row["arm"], row["slot"]
        require(arm in WEIGHTS and type(slot) is int and 0 <= slot < len(prompts), "EXACT_FORMAT_RESULT_CELL")
        cell = prompts[slot]
        raw = row.get("text")
        scored = GENERATION_OUTCOMES.get(row["outcome"], "error")
        require((scored == "error" and raw is None) or (type(raw) is str and len(raw) <= 8192),
                "BOUNDED_PRIVATE_PREDICTION")
        prediction = dict(weight=arm, pair=cell["pair"], variant=cell["variant"], outcome=scored,
                          generated_positions=row.get("generated_positions"), text=raw)
        trace = {key: val for key, val in row.items() if key != "text"}
        contract.put(folder / f"{arm}-{slot:02d}.json", contract.wire(dict(prediction=prediction, trace=trace)))

    native.__dict__.update(_exposed=input_closure, _save=persist)
    return native, contract


def seal_result(output, request, contract, prompts, facts, failure):
    summary = {}
    rows = []
    trace_sha = {}
    for arm in WEIGHTS:
        for cell in prompts:
            slot = cell["slot"]
            member = output / f"{arm}-{slot:02d}.json"
            key = f'{arm}.{cell["variant"]}'
            counts = summary.setdefault(key, dict(planned=0, eos=0, stop=0, cap=0, error=0, missing=0))
            counts["planned"] += 1
            if not member.exists():
                counts["missing"] += 1
                continue
            raw = contract.read(member, 32 << 10)
            trace_sha[member.name] = sha256(raw).hexdigest()
            pred = json.loads(raw)["prediction"]
            require(pred["weight"] == arm and pred["pair"] == cell["pair"] and pred["variant"] == cell["variant"]
                    and pred["outcome"] in {"eos", "stop", "cap", "error"}, "PRIVATE_RESULT_CELL_MISMATCH")
            counts[pred["outcome"]] += 1
            rows.append(pred)
    payload = b"".join(contract.wire(row) for row in rows)
    contract.put(output / "predictions.private.jsonl", payload)
    completed = (failure is None and facts["model_loads"] == 1 and facts["actual_generate_calls"] == 64
                 and facts["paired_equal_native_inputs"] == 32 and facts["adapter_tensors_verified"] == 504
                 and all(row["missing"] == row["error"] == 0 for row in summary.values()))
    report = dict(request=request, step=facts["step"], planned=64, observed=len(rows), completed=completed,
                  native_verification=facts, counts=summary, failure=failure, traces_SHA256=trace_sha,
                  private_prediction_SHA256=sha256(payload).hexdigest(), private_prediction_bytes=len(payload),
                  labels_opened=0, scored_samples=0, training_updates=0)
    contract.put(output / "result.json", contract.wire(report))
    return report


def run(args):
    prompts = read_inputs(args.input)
    native, contract = bind(args, prompts)
    args.requests_sha, args.images_sha = REQUESTS, IMAGES
    owner = native.authority(args)
    args.output.mkdir(mode=0o700)
    facts = dict(step=owner["step"], model_loads=0, actual_generate_calls=0, adapter_tensors_verified=0,
                 paired_equal_native_inputs=0, cache_position_repair={"arms": {
                     weight:dict(slots=0, decisions=0, none_positions=0, supplied_positions=0) for weight in WEIGHTS}})
    current = dict(phase="inputs")
    failure = None

    def timeout(*_):
        raise TimeoutError("NATIVE_FORMAT_DIAGNOSTIC_DEADLINE")

    signal.signal(signal.SIGALRM, timeout)
    try:
        remaining = owner["deadline"] - time.time() - 10
        require(remaining > 0, "TIMED_OUT_BEFORE_NATIVE_FORMAT_RUNTIME")
        signal.setitimer(signal.ITIMER_REAL, remaining)
        native.native(args, owner, facts, current)
    except BaseException as error:
        failure = dict(type=type(error).__name__, phase=current["phase"], slot=current.get("slot"), arm=current.get("arm"),
                       hashed_detail=sha256(str(error).encode()).hexdigest())
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return 0 if seal_result(args.output, args.request, contract, prompts, facts, failure)["completed"] else 2


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", required=True, type=Path)
    cli.add_argument("--verify-input-only", action="store_true")
    for name in ("eos-source", "native-source", "model", "model-receipt", "resume-receipt", "checkpoint", "reload-tool",
                 "owner", "output"):
        cli.add_argument("--" + name, type=Path)
    cli.add_argument("--request")
    cli.add_argument("--owner-sha")
    args = cli.parse_args()
    if args.verify_input_only:
        print(json.dumps(dict(valid=bool(read_inputs(args.input)), request_rows=32, planned=64, labels_opened=0)))
        return 0
    required = (args.eos_source, args.native_source, args.model, args.model_receipt, args.resume_receipt, args.checkpoint,
                args.reload_tool, args.owner, args.output, args.request, args.owner_sha)
    require(all(value is not None for value in required), "EXACT_NATIVE_RUN_ARGS_REQUIRED")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
