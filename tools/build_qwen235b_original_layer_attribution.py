"""Derive a new immutable same-grad control package from the original 4490 sources."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


BASE_WORKER = "abceea5a1753266bb146256159d148f1344da443a8fcca1b2ee6ee92c1ce6595"
BASE_LAUNCHER = "120b9b13b62bfc822859b8f657b5bb0b6c4af2ca6664c1900ab2ea86ce20d04e"
WORKER = "check_qwen235b_native_original_layer_tp4.py"
LAUNCHER = "launch_qwen235b_original_layer_tp4.py"
HELPER = "qwen235b_layer_bf16_equality_diagnostics.py"
ORIGINAL_SCOPE = "qwen235b-original-layer2-bf16-local-tp4ep4sp-v1"
NEW_SCOPE = "qwen235b-original-layer2-bf16-local-tp4ep4sp-same-grad-v2"
ORIGINAL_ERR = "ce088032011f4fcf56e6189b6c332e76f2816c7e99b12ba58509c58417c0ee06"


ORIGINAL_COMPARE = '''            with torch.no_grad():
                control = forward()
            base = [(value, value._version) for value in layer.parameters()]
            adapters = []
            for offset, key in enumerate(("linear_qkv", "linear_proj")):
                module = LocalAttentionLoRA(getattr(layer.self_attention, key), rank=8, alpha=16, seed=2352511 + offset)
                setattr(layer.self_attention, key, module)
                adapters.append(module)
            actual = forward()
            torch.testing.assert_close(actual, control, rtol=0, atol=0)'''

SAME_GRAPH_COMPARE = '''            from qwen235b_layer_bf16_equality_diagnostics import attribution

            base = [(value, value._version) for value in layer.parameters()]

            def inject_zero_adapters():
                adapters = []
                for offset, key in enumerate(("linear_qkv", "linear_proj")):
                    module = LocalAttentionLoRA(getattr(layer.self_attention, key), rank=8, alpha=16, seed=2352511 + offset)
                    setattr(layer.self_attention, key, module)
                    adapters.append(module)
                return adapters

            actual, adapters = attribution(layer, forward, inject_zero_adapters, phase, device,
                                            parallel_state.get_tensor_model_parallel_rank(), DEVICES)'''


def replace_exact(source, before, after):
    if source.count(before) != 1:
        raise ValueError("The exact frozen source boundary changed")
    return source.replace(before, after)


def pinned_source(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unrelated source changed: {path.name}")
    return raw.decode("utf-8")


def derive(source):
    worker = replace_exact(pinned_source(source / WORKER, BASE_WORKER), ORIGINAL_COMPARE, SAME_GRAPH_COMPARE)
    worker = replace_exact(worker, 'if len(routed) != 2 or routed[0] != routed[1] or not routed[0]["tokens"]:',
                           'if len(routed) != 4 or routed[0] != routed[1] or routed[0] != routed[3] or not routed[0]["tokens"]:')
    worker = replace_exact(worker, 'loss=loss.item(), routing=routed,', 'loss=loss.item(), routing=[routed[0], routed[3]],')
    launcher = replace_exact(pinned_source(source / LAUNCHER, BASE_LAUNCHER), f'LABEL = "{ORIGINAL_SCOPE}"',
                             f'LABEL = "{NEW_SCOPE}"')
    launcher = replace_exact(launcher, '    current_slot(parent, opts.node)\n',
                             f'''    previous = slurm("sacct", "-j", "1194900.4490", "--duplicates", "-n", "-P", "-o", "JobIDRaw,State,ExitCode")
    if [line for line in previous if line.startswith("1194900.4490|")] != ["1194900.4490|FAILED|1:0"]:
        raise ValueError("The original comparison attempt is not in its exact terminal state")
    read_pinned(project / "results/{ORIGINAL_SCOPE}/stderr", "{ORIGINAL_ERR}")
    current_slot(parent, opts.node)
''')
    helper = (source / HELPER).read_bytes()
    built = {WORKER: worker.encode("utf-8"), LAUNCHER: launcher.encode("utf-8"), HELPER: helper}
    for name, body in built.items():
        compile(body, name, "exec")
    return built


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    derived = derive(args.source)
    args.output.mkdir(mode=0o700, exist_ok=False)
    files = {}
    for filename, body in derived.items():
        with (args.output / filename).open("xb") as stream:
            stream.write(body)
        files[filename] = sha256(body).hexdigest()
    print(json.dumps({"scope": NEW_SCOPE, "generated_sources": files}, sort_keys=True))
