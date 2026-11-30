"""Freeze one direct native teacher-versus-generation EOS comparison."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "training-llava-clevr-teacher-forced-eos-v1/worker.py"
BASE_SHA = "721c10f1cd3ecdaaa12d815f8b53d8adc2dd40e76c0a26c5214183c7e87b8971"
EVIDENCE = {
    "specialized-llava-5840-native-teacher-forced-eos-64-pairs.json": "b41cb15d3fc2f29c6e09e444ac72f21ade287fe4e0004b7c68c97dc5aab54b45",
    "specialized-llava-original5798-exposed-eos-both-cap-and-n14-refill.json": "93fd085480c8672a22b604e9228ec89309255932a1c9d8fa4ec6a55f1fada6ce",
}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def exact(path, expected):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == expected, "EXACT_ORIGINAL_EOS_EVIDENCE_OR_SOURCE")
    return raw


def swap(text, old, new):
    need(text.count(old) == 1, "EXACT_SAME_PREFIX_WORKER_ANCHOR: " + old[:80])
    return text.replace(old, new, 1)


def worker():
    archive = HERE.parents[2] / "results/bw1000/2026-11-30"
    a, b = (json.loads(exact(archive / name, digest)) for name, digest in EVIDENCE.items())
    need(a["gpu_step"] == "1103606.5840" and a["verified_pairs"] == 64 and a["generation_calls"] == 0
         and b["real_GPU"] == "1103606.5798" and b["conclusion"]["cap_without_eos"] == 2,
         "EXACT_DISTINCT_HISTORICAL_OBSERVATIONS")
    text = exact(BASE, BASE_SHA).decode()
    text = swap(text, '    source = source.replace(old, \'and _verify_inputs(args, probe),\', 1)',
                """    source = source.replace(old, 'and _verify_inputs(args, probe),', 1)
    gate = '    current["phase"] = "load_base"'
    need(source.count(gate) == 1, "EXACT_BEFORE_MODEL_LOAD_ANCHOR")
    source = source.replace(gate, '    _verify_inputs(args, probe)\\n' + gate, 1)""")
    text = swap(text, '    native.__dict__.update(_measure=measure, _verify_inputs=load_inputs)',
                '    sys.path.insert(0, str(path))\n'
                '    native.__dict__.update(_measure=same_prefix_native, _verify_inputs=verify_inputs)')
    text = swap(text, '    return native, contract', '    global _cache_patch, _cache_counts\n'
                '    _cache_patch, _cache_counts = native.cache_patch, native.cache_counts\n'
                '    return native, contract')
    text = swap(text, "return batch, labels, caption, eos_pos, tensor_pins", "return batch, labels, caption, eos_pos, tensor_pins, prefix")
    start, end = text.index("def measure(args,"), text.index("def run(args):")
    text = text[:start] + (HERE / "comparison.inc.py").read_text(encoding="utf-8") + "\n\n" + text[end:]
    text = swap(text, "    args.output.mkdir(mode=0o700)\n    facts = dict(step=owner",
                '    need(args.request != "6da514c15e7a42aa9b03bbd0a8215c39"\n'
                '         and not args.request.startswith("a813eefbc0a6"), "EXACT_FRESH_DIAGNOSTIC_SCOPE")\n'
                '    args.output.mkdir(mode=0o700)\n    facts = dict(actual_generate_calls=0, step=owner')
    text = swap(text, '    passed = (failure is None and len(cells) == facts["actual_forward_calls"] == 2*ROWS',
                '    passed = (failure is None and len(cells) == facts["actual_forward_calls"] == facts["actual_generate_calls"] == 2')
    text = swap(text, 'and facts["paired_native_inputs"] == ROWS)', 'and facts["paired_native_inputs"] == 1)')
    text = swap(text, 'planned=2*ROWS, observed=len(cells), missing=2*ROWS-len(cells),',
                'planned=2, observed=len(cells), missing=2-len(cells),')
    text = swap(text, "optimizer_updates=0, heldout_rows=0, generation_calls=0)))",
                'optimizer_updates=0, heldout_rows=0, generation_calls=facts["actual_generate_calls"],\n'
                '        historical_prompt_equality_established=False, supervised_mask_authorized=False)))')
    compile(text, "worker.py", "exec")
    return text.encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = worker()
    with args.out.open("xb") as stream:
        stream.write(raw)
    print(json.dumps(dict(bytes=len(raw), SHA256=sha256(raw).hexdigest(), GPU_GO=False)))
