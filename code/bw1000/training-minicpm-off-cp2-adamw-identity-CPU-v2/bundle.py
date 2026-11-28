"""Render only the v2 diagnostic delta, preserving the v1 and original GPU sources."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "training-minicpm-off-cp2-adamw-identity-CPU-v1"
PINS = {
    "probe.py": (V1 / "probe.py", "b7a429533056de2f94cbafacd37a44c1ddbd5d572d889cd5a3ae89ea13364045"),
    "mapping.py": (V1 / "mapping.py", "41cde09fea081c938c5aad4263042fbf61166cb9f83286ddd141659b1abcb49a"),
    "order.py": (HERE.parent / "training-minicpm-off-cp2-resume3-order-proof-v3/probe.py",
                 "d3ae5c9ce3fefcb81079003d7e0919cfce80d81ced5d4beb46d086cf0abbf74d"),
    "providers.py": (HERE.parent / "training-minicpm-usgs-native88-CPU-v1/providers.py",
                     "4196a19e4f3fae4eb399ef76f752bbd4f009267abaebd4379237d71373951479"),
}


def delta(v1):
    def replace(old, new):
        nonlocal v1
        if v1.count(old) != 1:
            raise ValueError("Exact v1 source anchor differs: " + old[:80])
        v1 = v1.replace(old, new)
    replace("import mapping", "import activation\nimport mapping")
    replace('{"probe.py", "mapping.py", "order.py", "providers.py"}',
            '{"probe.py", "activation.py", "mapping.py", "order.py", "providers.py"}')
    replace('args.request not in {V5_REQUEST, order.OFF_REQUEST}',
            'args.request not in {V5_REQUEST, order.OFF_REQUEST, activation.PRIOR_REQUEST}')
    replace('for root in (HERE, order.RUN, order.CP2, V5, order.PROCESSOR, order.SWIFT.parent.parent,',
            'for root in (HERE, order.RUN, order.CP2, V5, activation.PRIOR_ROOT, order.PROCESSOR, order.SWIFT.parent.parent,')
    replace('    model = cpu_model(torch, files, processor.model_info.config, report)',
            '''    model = activation.training_model(torch, files, processor, parsed, args, report, output, validate,
                                    cpu_model)''')
    replace('        validated, _ = validate(model, args, 10822656)',
            '''        validated, _ = validate(model, args, 10822656)
        report["actual_original_validator_returned"] = True''')
    replace('def cpu_optimizer(torch, model, args, named, report):',
            'def cpu_optimizer(torch, model, args, named, report, saved_groups, saved_shapes, sorted_names):')
    replace('    need(type(created) is torch.optim.AdamW and not created.state, "REAL_NATIVE_ADAMW_EMPTY_STATE")',
            '''    report["actual_TYPE"] = {"trainer_type_SHA256": report["trainer_optimizer_type_SHA256"],
                             "exact_underlying_torch_adamw": report["native_is_exact_torch_adamw"],
                             "accelerate_type_verified": False}
    if isinstance(created, torch.optim.Optimizer):
        report["actual_ORDER"] = mapping.project(saved_groups, saved_shapes, created.param_groups, named, sorted_names)
    need(type(created) is torch.optim.AdamW and not created.state, "REAL_NATIVE_ADAMW_EMPTY_STATE")''')
    replace('    current_names = mapping.named_groups(wrapped.param_groups, named)',
            '''    report["actual_TYPE"]["accelerate_type_verified"] = True
    report["actual_TYPE"]["accelerate_optimizer_type_SHA256"] = report["accelerate_wrapper_type_SHA256"]
    current_names = mapping.named_groups(wrapped.param_groups, named)''')
    replace('        observed_groups = cpu_optimizer(torch, model, args, named, report)',
            '''        observed_groups = cpu_optimizer(torch, model, args, named, report, saved_groups, saved_shapes, gate_sorted)''')
    replace('("minicpm-cp2-adamw-identity-" + args.request)', '("minicpm-cp2-adamw-identity-v2-" + args.request)')
    replace('historical_5517_outcome_SHA256=OLD, historical_5517_live_wrapper_observed=False,',
            '''historical_5517_outcome_SHA256=OLD, historical_5517_live_wrapper_observed=False,
                  original_5530_result_SHA256=activation.PRIOR_RESULT,
                  production_identity_gate_changed=False,''')
    return v1


def sources():
    result = {}
    for name, (path, digest) in PINS.items():
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Frozen dependency differs: " + name)
        result[name] = raw
    result["probe.py"] = delta(result["probe.py"].decode()).encode()
    result["activation.py"] = (HERE / "activation.py").read_bytes().replace(b"\r\n", b"\n")
    for name, raw in result.items():
        compile(raw, name, "exec")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    files = sources()
    raw = (json.dumps({name: {"bytes": len(data), "SHA256": sha256(data).hexdigest()}
                       for name, data in files.items()}, sort_keys=True) + "\n").encode()
    args.output.mkdir(mode=0o700)
    for name, data in {**files, "SOURCE_FILES.json": raw}.items():
        with (args.output / name).open("xb") as handle:
            handle.write(data)
    print(sha256(raw).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
