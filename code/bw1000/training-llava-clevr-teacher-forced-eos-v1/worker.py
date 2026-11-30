"""Measure native EOS rank for LLaVA base and CP25 on all 64 frozen training rows."""

import argparse
import ast
import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import sys
import time
from types import ModuleType


NATIVE = {
    "native.py": "4fdaa114b90109b361d46bae8c61a139f8c51b69cd907407b27b68532b3faecc",
    "contract.py": "62bd2a9554645ab615320e227b69abb09a93804a5fe390987dea56a3f2947b47",
}
BINDING = "d00032b2f0e5eced239d87b2d3f3164c43f369bc3796b0a1180913f3a8950b8b"
AUDIT = "232a63a0e214e0994a040954aedb69b2707022f88b580993b378381a8188123e"
POLICY = "f58d4aaa30f8b5c1453e287454ee10385af19770510dd59cbb7afbab5c2d7781"
TEMPLATE = "cc1629c8a84b764b530895692e4e04322aa6732281be229efce9e98752e113cc"
ARMS = ("base", "cp25")
ROWS = 64
VISION_KEYS = ("pixel_values", "image_grid_thw", "image_sizes", "pixel_attention_mask")
TRAIN_INPUT = '''    for name in ("requests.jsonl", "IMAGES.json", *(f"images/{i:02d}.png" for i in range(16))):
        readonly(args.input / name)
    prompts = inputs(args.input, args.requests_sha, args.images_sha)
'''


def need(condition, code):
    if not condition:
        raise ValueError(code)


def read(path, pin, limit):
    need(path.is_absolute() and path.resolve(strict=True) == path and path.is_file()
         and os.statvfs(path).f_flag & os.ST_RDONLY, "CANONICAL_READ_ONLY_MEMBER")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    need(0 < len(raw) <= limit and sha256(raw).hexdigest() == pin, "FROZEN_MEMBER_IDENTITY")
    return raw


def derive(raw):
    need(sha256(raw).hexdigest() == NATIVE["native.py"], "EXACT_V4_NATIVE_PROVENANCE")
    source = raw.decode("utf8")
    need(source.count(TRAIN_INPUT) == 1, "EXACT_NATIVE_INPUT_ANCHOR")
    source = source.replace(TRAIN_INPUT, "", 1)
    begin = source.index("    template = get_template(processor, template_type=None")
    end = source.index('    current["phase"] = "asset_continuity"', begin)
    source = source[:begin] + '''    _measure(args, facts, current, model, processor, saved, probe, torch,
             get_template, TransformersEngine, AdapterRequest, get_peft_model_state_dict, tensor_identity)
''' + source[end:]
    old = 'and inputs(args.input, args.requests_sha, args.images_sha) == prompts,'
    need(source.count(old) == 1, "EXACT_NATIVE_ASSET_CONTINUITY")
    source = source.replace(old, 'and _verify_inputs(args, probe),', 1)
    ast.parse(source, feature_version=(3, 10))
    return source


def bind(path):
    need("contract" not in sys.modules, "UNSHADOWED_V4_CONTRACT")
    raw = {name: read(path / name, pin, 64 << 10) for name, pin in NATIVE.items()}
    contract = ModuleType("contract")
    contract.__file__ = str(path / "contract.py")
    sys.modules["contract"] = contract
    exec(compile(raw["contract.py"], contract.__file__, "exec"), vars(contract))
    native = ModuleType("llava_v4_teacher_forced_eos")
    native.__file__ = str(path / "native.py")
    native.__dict__.update(_measure=measure, _verify_inputs=load_inputs)
    exec(compile(derive(raw["native.py"]), native.__file__, "exec"), vars(native))
    return native, contract


def load_inputs(args, probe):
    binding = json.loads(read(args.train_binding, BINDING, 16 << 10))
    audit = json.loads(read(args.audit, AUDIT, 64 << 10))
    need(audit["step"] == "1103606.5837" and audit["passed"] is True and len(audit["rows"]) == ROWS
         and audit["training_and_generation_EOS_equal"] is True, "TERMINAL_INPUT_AUDIT")
    data = probe.source_rows(args.input)
    probe.check_binding(data, binding)
    rows = []
    for (row, row_sha), pin, prior in zip(data, binding["rows"], audit["rows"]):
        need(prior["ordinal"] == pin["ordinal"] and prior["row_sha256"] == row_sha
             and prior["image_sha256"] == pin["sha256"] and prior["visual_inputs_equal"] is True
             and prior["shift_boundary"]["exact_prefix_equal"] is True, "SOURCE_AND_PRIOR_AUDIT_BOUND")
        rows.append((row, pin, prior["shift_boundary"]["supervised_target_SHA256"]))
    return rows


def supervised_positions(ids, labels, eos, expected_sha):
    active = [pos for pos, label in enumerate(labels) if label != -100]
    need(len(ids) == len(labels) and bool(active) and active[0] > 0, "EXACT_SHIFTED_LABEL_SHAPE")
    need(active == list(range(active[0], active[-1] + 1))
         and all(ids[pos] == labels[pos] for pos in active), "CONTIGUOUS_NATIVE_SUPERVISION")
    targets = [labels[pos] for pos in active]
    signature = sha256(json.dumps(targets, separators=(",", ":")).encode()).hexdigest()
    terminal = [pos for pos in active if labels[pos] in eos]
    need(signature == expected_sha and len(terminal) == 1 and active[0] < terminal[0] < active[-1],
         "EXACT_PRIOR_SUPERVISION_AND_SINGLE_INTERIOR_EOS")
    return list(range(active[0], terminal[0])), terminal[0]


def measure_row(logits, labels, caption, eos_position, torch):
    need(logits.ndim == 3 and tuple(logits.shape[:2]) == (1, len(labels))
         and logits.shape[2] > max(labels[pos] for pos in [*caption, eos_position]),
         "FULL_CAUSAL_VOCABULARY_LOGITS")
    positions = [*caption, eos_position]
    scores = logits[0, [pos - 1 for pos in positions]].float()
    need(bool(torch.isfinite(scores).all()), "FINITE_SELECTED_NEXT_TOKEN_LOGITS")
    wanted = torch.tensor([labels[pos] for pos in positions], dtype=torch.long, device=scores.device)
    target = scores.gather(1, wanted[:, None]).squeeze(1)
    logprobs = target - torch.logsumexp(scores, dim=1)
    eos_scores = scores[-1]
    greater = int((eos_scores > target[-1]).sum().item())
    ties = int((eos_scores == target[-1]).sum().item())
    return dict(eos_rank_lower=greater+1, eos_rank_upper=greater+ties,
                eos_is_argmax=bool(eos_scores.argmax() == wanted[-1]),
                eos_log_probability=float(logprobs[-1].item()),
                caption_tokens=len(caption), caption_mean_nll=float(-logprobs[:-1].mean().item()),
                caption_argmax_matches=int((scores[:-1].argmax(dim=1) == wanted[:-1]).sum().item()),
                vocabulary_size=int(scores.shape[1]))


def make_batch(args, row, pin, suffix_sha, training, inference, eos, probe, torch, tensor_identity):
    relative = pin["path"]
    image = {key: pin[key] for key in ("path", "bytes", "sha256")}
    need(probe.image_pin(args.input, relative) == image, "FROZEN_TRAIN_IMAGE")
    sample = copy.deepcopy(row)
    sample["images"] = [str(args.input / relative)]
    batch = training.data_collator([training.encode(sample)])
    answerless = dict(messages=[copy.deepcopy(row["messages"][0])], images=[str(args.input / relative)])
    prefix = inference.data_collator([inference.encode(answerless)])
    labels = batch.pop("labels")[0].tolist()
    ids = batch["input_ids"][0].tolist()
    caption, eos_pos = supervised_positions(ids, labels, eos, suffix_sha)
    need(prefix.get("labels") is None and prefix["input_ids"][0].tolist() == ids[:caption[0]],
         "TRAIN_TO_INFER_NATIVE_PREFIX_IDENTITY")
    need(batch["attention_mask"][0].tolist() == [1] * len(ids)
         and prefix["attention_mask"][0].tolist() == [1] * caption[0], "UNPADDED_SINGLE_ROW")
    probe.checked_pixels(batch["pixel_values"], torch)
    for key in VISION_KEYS:
        left, right = batch.get(key), prefix.get(key)
        if left is not None or right is not None:
            need(left is not None and right is not None and tensor_identity(left, torch) ==
                 tensor_identity(right, torch), "TRAIN_TO_INFER_NATIVE_VISUAL_IDENTITY")
    tensor_pins = {key: tensor_identity(batch[key], torch) for key in ("input_ids", "attention_mask", *VISION_KEYS)
                   if batch.get(key) is not None}
    return batch, labels, caption, eos_pos, tensor_pins


def measure(args, facts, current, model, processor, saved, probe, torch, get_template,
            TransformersEngine, AdapterRequest, get_peft_model_state_dict, tensor_identity):
    current["phase"] = "teacher_forced_input"
    rows = load_inputs(args, probe)
    policy = json.loads(read(args.model / "generation_config.json", POLICY, 225))
    members = policy["eos_token_id"]
    eos = {members} if type(members) is int else set(members)
    native_eos = processor.tokenizer.eos_token_id
    need(eos == ({native_eos} if type(native_eos) is int else set(native_eos)), "DEPLOYED_EOS_IDENTITY")
    read(Path("/swift-runtime/site/swift/template/base.py"), TEMPLATE, 256 << 10)
    opts = dict(template_type=None, max_length=4096, max_pixels=262144, padding_side="right",
                padding_free=False, truncation_strategy="raise")
    training = get_template(processor, **opts)
    inference = get_template(processor, **opts)
    engine = TransformersEngine(model, template=inference, max_batch_size=1)
    training.set_mode("train")
    inference.set_mode("transformers")
    need(all(t.template_meta.template_type == "llava_onevision1_5" and t.sequence_parallel_size == 1
             and not t.padding_free for t in (training, inference)), "FROZEN_NATIVE_TEMPLATES")
    from contract import put, wire

    paired = {}
    for arm in ARMS:
        current.update(phase="teacher_forced_weight_arm", arm=arm, ordinal=None)
        if arm == "base":
            need(engine.model is model and not hasattr(model, "peft_config"), "UNMODIFIED_BASE_ARM")
        else:
            name = "llava_original5000_cp25"
            need(engine._get_adapter_names(AdapterRequest(name=name, path=str(args.checkpoint))) == [name]
                 and engine.model.get_base_model() is model and set(engine.model.peft_config) == {name},
                 "ACTUAL_CP25_ARM")
            engine.model.set_adapter(name)
            need(engine.model.active_adapter == name, "ACTIVE_CP25_ADAPTER")
            live = get_peft_model_state_dict(engine.model, adapter_name=name)
            need(set(live) == set(saved) and all(live[key].shape == value.shape and live[key].dtype == value.dtype
                 and torch.equal(live[key].detach().cpu(), value) for key, value in saved.items()),
                 "EXACT_LIVE_CP25_WEIGHTS")
            facts["adapter_tensors_verified"] = len(live)
            del live
        active = engine.model.eval().requires_grad_(False)
        for row, pin, suffix_sha in rows:
            ordinal = pin["ordinal"]
            current.update(phase="teacher_forced_forward", ordinal=ordinal)
            batch, labels, caption, eos_pos, tensor_pins = make_batch(
                args, row, pin, suffix_sha, training, inference, eos, probe, torch, tensor_identity)
            if arm == "base":
                paired[ordinal] = tensor_pins
            else:
                need(paired[ordinal] == tensor_pins, "IDENTICAL_PAIRED_MODEL_INPUT")
                facts["paired_native_inputs"] += 1
            with torch.inference_mode():
                _, prepared = training.pre_forward_hook(active, (), batch)
                prepared.update(use_cache=False, return_dict=True)
                output = active(**prepared)
                metrics = measure_row(output.logits, labels, caption, eos_pos, torch)
            facts["actual_forward_calls"] += 1
            put(args.output / f"{arm}-{ordinal:02d}.json", wire(dict(arm=arm, ordinal=ordinal, **metrics)))
            del output


def run(args):
    native, contract = bind(args.native_source)
    args.requests_sha, args.images_sha = BINDING, AUDIT
    owner = native.authority(args)
    args.output.mkdir(mode=0o700)
    facts = dict(step=owner["step"], model_loads=0, actual_forward_calls=0, adapter_tensors_verified=0,
                 paired_native_inputs=0)
    current = dict(phase="asset_pin")
    failure = None

    def timeout(*_):
        raise TimeoutError("TEACHER_FORCED_SINGLE_EPOCH")

    signal.signal(signal.SIGALRM, timeout)
    try:
        remaining = owner["deadline"] - time.time() - 10
        need(remaining > 0, "NO_NATIVE_BUDGET")
        signal.setitimer(signal.ITIMER_REAL, remaining)
        native.native(args, owner, facts, current)
    except BaseException as error:
        failure = dict(type=type(error).__name__, phase=current["phase"], arm=current.get("arm"),
                       ordinal=current.get("ordinal"), detail_sha256=sha256(str(error).encode()).hexdigest())
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    cells = {}
    for arm in ARMS:
        for ordinal in range(1, ROWS+1):
            name = f"{arm}-{ordinal:02d}.json"
            member = args.output / name
            if member.is_file():
                cells[name] = sha256(contract.read(member, 4096)).hexdigest()
    passed = (failure is None and len(cells) == facts["actual_forward_calls"] == 2*ROWS
              and facts["model_loads"] == 1 and facts["adapter_tensors_verified"] == 504
              and facts["paired_native_inputs"] == ROWS)
    contract.put(args.output / "result.json", contract.wire(dict(
        request=args.request, step=owner["step"], planned=2*ROWS, observed=len(cells), missing=2*ROWS-len(cells),
        completed=passed, failure=failure, native_verification=facts, cells_SHA256=cells,
        optimizer_updates=0, heldout_rows=0, generation_calls=0)))
    return 0 if passed else 2


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("native-source", "input", "train-binding", "audit", "model", "model-receipt", "resume-receipt",
                "checkpoint", "reload-tool", "owner", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--request", required=True)
    cli.add_argument("--owner-sha", required=True)
    raise SystemExit(run(cli.parse_args()))
