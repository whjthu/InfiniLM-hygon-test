"""Build a held, exact-source derivative of the 4501 single-layer experiment."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from build_qwen235b_original_layer_attribution import (
    HELPER, LAUNCHER, NEW_SCOPE as PRIOR_SCOPE, WORKER, derive as prior, replace_exact,
)

SCOPE = "qwen235b-original-layer2-bf16-local-tp4ep4sp-moe-boundary-v3"
TRACE = "qwen235b_layer_moe_boundary_trace.py"
PREVIOUS_LOGS = "827b25df0e5fc70fc91a4a6f830675b2a7826bec14fcd8f808421f7940c32501"
PREVIOUS_RECEIPT = "d6a9e33db41b98094009409736abeb942668cd638161e5781a2d866292fc95a1"
PREVIOUS_GENERATED = {
    WORKER: "114bce8044c4159b585ebdd78672bca869a7bb059b44776ef06a3f2ff7b54597",
    LAUNCHER: "5e27d5a0c13e752adb4269c921d4b6c2af154d3c4c69734e21febb4760235d58",
    HELPER: "f1c2b23c4c0d5ef5d5cd4339009aff199702a6c14644da240be99780b89ec7ec",
}


def derive(source):
    base = prior(source)
    if {name: sha256(body).hexdigest() for name, body in base.items()} != PREVIOUS_GENERATED:
        raise ValueError("The exactly executed 4501 source cannot be re-created")
    launcher = replace_exact(base[LAUNCHER].decode(), f'LABEL = "{PRIOR_SCOPE}"', f'LABEL = "{SCOPE}"')
    launcher = replace_exact(launcher, '    current_slot(parent, opts.node)\n', f'''    previous_trace = slurm("sacct", "-j", "1194900.4501", "--duplicates", "-n", "-P", "-o", "JobIDRaw,State,ExitCode")
    if [line for line in previous_trace if line.startswith("1194900.4501|")] != ["1194900.4501|FAILED|1:0"]:
        raise ValueError("The original same-gradient attempt is not in its exact terminal state")
    read_pinned(project / "results/{PRIOR_SCOPE}/stderr", "{PREVIOUS_LOGS}")
    read_pinned(project / "results/{PRIOR_SCOPE}-independent-terminal-v1.json", "{PREVIOUS_RECEIPT}")
    current_slot(parent, opts.node)
''')
    helper = base[HELPER].decode()
    helper = replace_exact(helper, 'from hashlib import sha256\n', '''from hashlib import sha256

from qwen235b_layer_moe_boundary_trace import (
    BoundaryTrace, compare_boundaries, trace_moe, verify_combine_edge, verify_provider,
)
''')
    helper = replace_exact(helper, '''        with torch.set_grad_enabled(grad_enabled):
            result = native_forward()''', '''        trace = BoundaryTrace()
        with torch.set_grad_enabled(grad_enabled), trace_moe(layer, trace):
            result = native_forward()
        moe_boundaries = trace.completed()
        verify_combine_edge(moe_boundaries)''')
    helper = replace_exact(helper, '"rng_changed": before != after}', '"rng_changed": before != after, "moe_boundaries": moe_boundaries}')
    helper = replace_exact(helper, '    base_rng = rng_checkpoint(device)', '''    moe_provider = verify_provider(layer)
    base_rng = rng_checkpoint(device)''')
    helper = replace_exact(helper, '    output_record("forward-attribution", ordinary_dropout=dropout, original_tensors=original, compared=compared,', '''    moe_comparisons = {
        name: compare_boundaries(a["moe_boundaries"], sample["moe_boundaries"])
        for name, sample in (("unwrapped_grad_repeat", b), ("unwrapped_no_grad", c), ("zero_lora_grad", d))
    }
    output_record("moe-boundary-attribution", provider=moe_provider, comparisons=moe_comparisons,
                  boundary_hashes={key: sample.pop("moe_boundaries")
                                   for key, sample in (("control", a), ("repeat", b), ("no_grad", c), ("zero_lora", d))})
    output_record("forward-attribution", ordinary_dropout=dropout, original_tensors=original, compared=compared,''')
    result = {**base, LAUNCHER: launcher.encode(), HELPER: helper.encode(), TRACE: (source / TRACE).read_bytes()}
    for filename, body in result.items():
        compile(body, filename, "exec")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generated = derive(args.source)
    args.output.mkdir(exist_ok=False)
    pins = {}
    for name, body in generated.items():
        with (args.output / name).open("xb") as stream:
            stream.write(body)
        pins[name] = sha256(body).hexdigest()
    print(json.dumps({"scope": SCOPE, "generated_sources": pins}, sort_keys=True))
