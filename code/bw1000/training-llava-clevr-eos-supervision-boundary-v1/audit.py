"""Measure the end of the native LLaVA supervision and the deployed inference prefix."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import ModuleType


PROBE_SHA = "446d4d0b27d9eff6488a6ebe07bce959fdf6e81b4f708e805c7c6cd237183aaf"
POLICY_SHA = "f58d4aaa30f8b5c1453e287454ee10385af19770510dd59cbb7afbab5c2d7781"


def eos_set(value):
    members = [value] if type(value) is int else value
    if type(members) is not list or not 0 < len(members) <= 64 or any(type(x) is not int or x < 0 for x in members):
        raise ValueError("invalid native EOS identity")
    return frozenset(members)


def summarize(train_ids, labels, generation_ids, eos):
    active = [i for i, value in enumerate(labels) if value != -100]
    if not active or len(train_ids) != len(labels) or not generation_ids:
        raise ValueError("invalid native labels or inference prefix")
    first, last = active[0], active[-1]
    terminal = [i for i in active if labels[i] in eos]
    prefix = train_ids[:first]
    common = next((i for i, (a, b) in enumerate(zip(prefix, generation_ids)) if a != b),
                  min(len(prefix), len(generation_ids)))
    suffix = [labels[i] for i in active]
    return dict(first_supervised_position=first, last_supervised_position=last,
                active_labels_contiguous=last-first+1 == len(active), eos_count=len(terminal),
                eos_is_final_supervised_target=terminal == [last],
                tokens_after_last_supervised=len(train_ids)-last-1,
                supervised_target_SHA256=sha256(json.dumps(suffix, separators=(",", ":")).encode()).hexdigest(),
                training_prefix_tokens=len(prefix), inference_prefix_tokens=len(generation_ids),
                common_prefix_tokens=common, exact_prefix_equal=prefix == generation_ids)


def same_visual(torch, training, inference):
    left = training if isinstance(training, (list, tuple)) else [training]
    right = inference if isinstance(inference, (list, tuple)) else [inference]
    return (len(left) == len(right) and all(a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape)
                                            and torch.equal(a, b) for a, b in zip(left, right)))


def inject(original):
    if sha256(original).hexdigest() != PROBE_SHA:
        raise ValueError("exact original zero-GRES probe required")
    text = original.decode("utf-8")
    points = {
        '        result["providers"].update(encode=identity(template.encode),\n': '''        generation_policy = json.loads(read(Path("/generation-policy.json"), 225, _policy_sha))
        generation_eos = _eos_set(generation_policy["eos_token_id"])
        result["training_and_generation_EOS_equal"] = generation_eos == eos_ids
        result["generation_policy_SHA256"] = _policy_sha
        inference = get_template(processor, template_type=None, max_length=4096, max_pixels=262144,
                                 padding_side="right", padding_free=False, truncation_strategy="raise")
        inference.set_mode("transformers")
        require(inference.template_meta.template_type == "llava_onevision1_5" and
                inference.sequence_parallel_size == 1 and not inference.padding_free, "T04_NATIVE_INFERENCE_TEMPLATE")
        result["native_inference_providers"] = dict(encode=identity(inference.encode),
                                                    collator=identity(inference.data_collator))
''',
        '                record.update(metrics, status="passed", image_sha256=pin["sha256"])\n': '''                inference_row = dict(messages=[copy.deepcopy(row["messages"][0])],
                                     images=[str(args.data / relative)])
                inference_encoded = inference.encode(inference_row)
                inference_batch = inference.data_collator([inference_encoded])
                inference_ids = inference_batch["input_ids"]
                require(inference_ids.device.type == "cpu" and inference_ids.ndim == 2 and
                        inference_ids.shape[0] == 1 and inference_batch.get("labels") is None,
                        "EXACT_ANSWERLESS_INFERENCE_COLLATOR")
                checked_pixels(inference_batch["pixel_values"], torch)
                record["shift_boundary"] = _summarize(ids, labels, inference_ids[0].tolist(), generation_eos)
                record["visual_inputs_equal"] = _same_visual(torch, collated["pixel_values"], inference_batch["pixel_values"])
''',
    }
    for point, addition in points.items():
        if text.count(point) != 1:
            raise ValueError("exact qualification source anchor missing")
        text = text.replace(point, addition + point, 1)
    ast.parse(text, feature_version=(3, 10))
    return text


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", required=True, type=Path)
    args, tail = cli.parse_known_args()
    if args.source.resolve(strict=True) != args.source or args.source.stat().st_size > 64 << 10:
        raise ValueError("canonical pinned probe source required")
    program = inject(args.source.read_bytes())
    module = ModuleType("qualified_native_cpu_eos_boundary")
    module.__file__ = str(args.source)
    module.__dict__.update(_policy_sha=POLICY_SHA, _eos_set=eos_set, _summarize=summarize, _same_visual=same_visual)
    exec(compile(program, module.__file__, "exec"), vars(module))
    sys.argv[1:] = tail
    return module.main()


if __name__ == "__main__":
    raise SystemExit(main())
