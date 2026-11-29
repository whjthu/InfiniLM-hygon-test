"""Run one paired diagnostic on the exact previously exposed CLEVR training image."""

import argparse
import ast
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import signal
import sys
import time
from types import ModuleType

from eos_contract import CAP, NativeStopTrace, attach, need


NATIVE = {
    "native.py": "4fdaa114b90109b361d46bae8c61a139f8c51b69cd907407b27b68532b3faecc",
    "contract.py": "62bd2a9554645ab615320e227b69abb09a93804a5fe390987dea56a3f2947b47",
    "repair.py": "22e3f95eb52192146834dcb4285080d9bc928a597bceab41d54c87e2ce119abe",
    "two_forward.py": "3f594f945ca414173fb83e7361ba10ae6d548b4a8c04d80f34f66e47a9204e0e",
}
IMAGE = {"name": "CLEVR_train_014344.png", "bytes": 193647,
         "SHA256": "e0e9e1c96951283e0ce9db9bf220499301a6d7b147dd1221793157b8b8f0912b"}
OLD_REQUEST_PREFIXES = ("7344da28bdbd", "354e5ebd0e01", "0f17a330cc2b")

INPUTS = '''    for name in ("requests.jsonl", "IMAGES.json", *(f"images/{i:02d}.png" for i in range(16))):
        readonly(args.input / name)
    prompts = inputs(args.input, args.requests_sha, args.images_sha)
'''
ORIGINAL = '''                    response, = engine.infer([InferRequest(messages=prompt["messages"],
                        images=[str(args.input / prompt["images"][0])])], cfg, use_tqdm=False, adapter_request=adapter)
                    if isinstance(response, BaseException):
                        raise response
                    choice, = response.choices
                    outcome = generation(current["ids"], current["eos"], engine.tokenizer.pad_token_id,
                                         choice.finish_reason, choice.token_ids)
                    need(type(choice.message.content) is str and len(choice.message.content) <= 8192,
                         "ACTUAL_NATIVE_DECODED_TEXT")
'''
OBSERVED = '''                    with _attach(model, trace):
                        response, = engine.infer([InferRequest(messages=prompt["messages"],
                            images=[str(args.input / prompt["images"][0])])], cfg, use_tqdm=False, adapter_request=adapter)
                    if isinstance(response, BaseException):
                        raise response
                    choice, = response.choices
                    row.update(trace.finish(current["ids"], choice.finish_reason))
'''


def derive(raw):
    need(sha256(raw).hexdigest() == NATIVE["native.py"], "EXACT_FROZEN_NATIVE_V4")
    original = raw.decode("utf-8")
    a = original.index("def native(args,")
    b = original.index("\ndef run(args):", a)
    body = original[a:b]
    updates = (
        ('for path in (args.input, args.input / "images", args.model,',
         'for path in (args.input, args.model,'),
        (INPUTS, "    prompts = _exposed(args)\n"),
        ('                row = dict(arm=arm, slot=slot, outcome="error", text=None)\n',
         '                row = dict(arm=arm, slot=slot, outcome="ERROR")\n'
         '                trace = _trace(torch)\n'),
        (ORIGINAL, OBSERVED),
        ('''                    row.update(outcome=outcome, text=choice.message.content)
                except Exception:
                    record(args.output, row)
                    raise
                record(args.output, row)
''', '''                except BaseException:
                    _save(args.output, dict(arm=arm, slot=slot, outcome="ERROR",
                                            observed_iterations=len(trace.tokens)))
                    raise
                _save(args.output, row)
'''),
        ('and inputs(args.input, args.requests_sha, args.images_sha) == prompts,',
         'and _exposed(args) == prompts,'),
    )
    for before, after in updates:
        need(body.count(before) == 1, "ONE_FROZEN_CALLER_ANCHOR_REQUIRED")
        body = body.replace(before, after, 1)
    patched = original[:a] + body + original[b:]
    ast.parse(patched)
    return patched


def pair_bindings(contract):
    prompt = dict(slot=0, images=[IMAGE["name"]], messages=[dict(role="user", content=contract.PROMPT)])
    return prompt, contract.sha(contract.wire(prompt)), contract.sha(contract.wire(IMAGE))


def bind(folder):
    need(folder.is_absolute() and folder.resolve(strict=True) == folder
         and os.statvfs(folder).f_flag & os.ST_RDONLY, "EXACT_NATIVE_READ_ONLY_MOUNT")
    sources = {}
    for name, expected in NATIVE.items():
        path = folder / name
        with path.open("rb") as stream:
            raw = stream.read((64 << 10) + 1)
        need(path.resolve(strict=True) == path and len(raw) <= 64 << 10 and sha256(raw).hexdigest() == expected,
             "FROZEN_NATIVE_MEMBER_CHANGED")
        sources[name] = raw
    need(not {"contract", "repair", "two_forward"}.intersection(sys.modules), "UNSHADOWED_NATIVE_MODULES")
    module = ModuleType("llava_original_v4_eos_diagnostic")
    module.__file__ = str(folder / "native.py")
    sys.path.insert(0, str(folder))
    exec(compile(derive(sources["native.py"]), module.__file__, "exec"), module.__dict__)
    contract = sys.modules["contract"]
    need(Path(contract.__file__) == folder / "contract.py" and contract.CAP == CAP, "ACTUAL_FROZEN_CONTRACT")

    def exposed(args):
        need({x.name for x in args.input.iterdir()} == {IMAGE["name"]}, "EXACT_EXPOSED_ONLY_INPUT_DIRECTORY")
        path = args.input / IMAGE["name"]
        module.readonly(path)
        payload = contract.read(path, IMAGE["bytes"], IMAGE["SHA256"], IMAGE["bytes"])
        from PIL import Image
        with Image.open(io.BytesIO(payload)) as image:
            need(image.format == "PNG" and image.size == (480, 320) and image.mode in ("RGB", "RGBA"),
                 "EXACT_EXPOSED_IMAGE_GEOMETRY")
            image.load()
        prompt, requests_sha, images_sha = pair_bindings(contract)
        need((requests_sha, images_sha) == (args.requests_sha, args.images_sha), "EXACT_EXPOSED_PAIR_BINDINGS")
        return [prompt]

    def save(folder, row):
        need(row["arm"] in contract.ARMS and row["slot"] == 0, "EXACT_DIAGNOSTIC_SLOT")
        contract.put(folder / f'{row["arm"]}-eos.json', contract.wire(row))

    module.__dict__.update(_attach=attach, _trace=NativeStopTrace, _save=save, _exposed=exposed)
    return module, contract


def run(args):
    need(not args.request.startswith(OLD_REQUEST_PREFIXES), "NEW_DIAGNOSTIC_SCOPE_REQUIRED")
    native, contract = bind(args.native_source)
    _, args.requests_sha, args.images_sha = pair_bindings(contract)
    owner = native.authority(args)
    args.output.mkdir(mode=0o700)
    facts = dict(step=owner["step"], model_loads=0, actual_generate_calls=0, adapter_tensors_verified=0,
                 paired_equal_native_inputs=0, cache_position_repair=dict(arms={
                     arm: dict(slots=0, decisions=0, none_positions=0, supplied_positions=0) for arm in contract.ARMS}))
    failure = None
    current = dict(phase="inputs")

    def timeout(*_):
        raise TimeoutError("BOUND_EXPOSED_PAIR_DEADLINE")

    signal.signal(signal.SIGALRM, timeout)
    try:
        remaining = owner["deadline"] - time.time() - 10
        need(remaining > 0, "TIMED_OUT_BEFORE_NATIVE_LOAD")
        signal.setitimer(signal.ITIMER_REAL, remaining)
        native.native(args, owner, facts, current)
    except BaseException as error:
        failure = dict(code=type(error).__name__, error_SHA256=sha256(str(error).encode()).hexdigest(),
                       arm=current.get("arm"), phase=current.get("phase"))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

    visits = {}
    for arm in contract.ARMS:
        result = args.output / f"{arm}-eos.json"
        visits[arm] = (contract.parse(contract.read(result, 16 << 10)) if result.exists()
                       else {"arm": arm, "outcome": "MISSING"})
    complete = (failure is None and facts["model_loads"] == facts["paired_equal_native_inputs"] == 1
                and facts["adapter_tensors_verified"] == 504 and facts["actual_generate_calls"] == 2
                and all(row["outcome"] not in ("ERROR", "MISSING") for row in visits.values()))
    report = dict(request=args.request, step=owner["step"], completed_diagnostic=complete, planned_arms=2,
                  arms=visits, failure=failure, exposed_image_SHA256=IMAGE["SHA256"],
                  paired_native_input_equal=facts["paired_equal_native_inputs"] == 1,
                  adapter_tensors_verified=facts["adapter_tensors_verified"], model_loads=facts["model_loads"],
                  native_cache_repair=facts["cache_position_repair"], heldout_inputs_opened=0,
                  new_training_updates=0, scored_samples=0)
    contract.put(args.output / "result.json", contract.wire(report))
    return 0 if complete else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native-source", "input", "model", "model-receipt", "checkpoint", "resume-receipt",
                 "reload-tool", "owner", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--request", required=True)
    parser.add_argument("--owner-sha", required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
