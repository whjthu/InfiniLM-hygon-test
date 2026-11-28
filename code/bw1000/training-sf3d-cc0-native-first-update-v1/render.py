"""Render only the SF3D source delta and reopen the existing two CC0 inputs."""
import argparse
import ast
from hashlib import sha256
import importlib.util
import json
from pathlib import Path, PurePosixPath
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OLD = HERE.parent / "training-sf3d-surface-cache-observer-v1"
SOURCE_READER = HERE.parent / "training-sf3d-constant-pbr-cc0-view-v1/prepare_cohort.py"
ADMISSION = REPO / "coordination/tasks/training-t11-sf3d-original-weights-v1.json"
ATTESTATION = REPO / "results/bw1000/2026-11-28/specialized-sf3d-cc0-two-object-native-parser-local.json"
REAL = REPO / "local-only/sf3d-cc0-constant-pbr-two-object-native-cohort-v1"
HELPER = "generation/src/gencuda/backends/first_positive_material.py"
CLI = "generation/src/gencuda/cli.py"


def pin(raw):
    return dict(bytes=len(raw), SHA256=sha256(raw).hexdigest())


def read(path, expected, cap=131072):
    with path.open("rb") as stream:
        raw = stream.read(cap + 1)
    actual = pin(raw)
    digest = expected["SHA256"] if isinstance(expected, dict) else expected
    if len(raw) > cap or actual["SHA256"] != digest or isinstance(expected, dict) and actual != expected:
        raise ValueError("FROZEN_SOURCE_OR_DATA_SHA")
    return raw


def import_exact(name, path, sha):
    raw = read(path, sha)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def bind_cohort(root):
    read(SOURCE_READER, "4c91773855d4c9be07eac74d052b82cb814dc2a5db613514a8759a7b4b045104")
    receipt = json.loads(read(root / "RESULT.json", "ba25813f4bd831e4a1f9f80024d7b520585a92793e001133e6a529486b766ad0"))
    actual = json.loads(read(ATTESTATION, "3bd4b212893a3dd7ac366f6c6b7d902a9ee305f4a9eb0b948b2e3e709a3e7d89"))
    if (receipt["native_loader_rows"], receipt["model_loads"], receipt["native_feature_rows"], receipt["optimizer_updates"]) != (2, 0, 0, 0):
        raise ValueError("EXACT_EXISTING_CC0_PARSER_QUALIFICATION")
    if any(receipt[key] != actual[key] for key in ("groups", "native_loader_rows", "generated_reader", "training_manifest",
                                                   "input_identity_SHA256", "label_identity_SHA256")):
        raise ValueError("EXACT_EXISTING_CC0_PARSER_PROVENANCE")
    body = read(root / "train-manifest.json", dict(bytes=771, SHA256=
                "24616c2bbba4911f44c8e5f08b2690003d15c34a21bfa2d4446b4ed6faf5487d"))
    value = json.loads(body)
    groups = ("metal_tool_chest", "painted_wooden_stool")
    if value["recipe"] != ("sf3d-cc0-constant-material-two-object-v1") or tuple(row["group"] for row in value["train"]) != groups:
        raise ValueError("EXACT_ORDERED_CC0_GROUPS")
    for row in value["train"]:
        for role, suffix in (("image", ".png"), ("target", ".npz")):
            name = row["group"] + suffix
            if row[role] != name:
                raise ValueError("EXACT_CC0_TRAIN_ONLY_MEMBER")
            read(root / name, row[role + "_pin"], 8192)
    return value, read(root / "surface_inputs.py", receipt["generated_reader"])


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("EXACT_UNCHANGED_NATIVE_TRAINING_ANCHOR")
    return source.replace(old, new, 1)


def render(root=REAL):
    weights = json.loads(read(ADMISSION, "4efb7d96bb93c1fbcb6952b539e1598388aa149445cf7a0d3ad0b0e910954dee"))
    if weights["state"] != "COPY_NOT_EXECUTED_AUTO_REVIEW_APPROVAL_PENDING":
        raise ValueError("RECONCILE_ORIGINAL_WEIGHT_APPROVAL_BEFORE_NEW_SCOPE")
    observer = import_exact("published_sf3d_cache_observer_renderer", OLD / "render_observed.py",
                            "9e6d4dfbbb74eca6943dfa31347f10ed5bfd1ae59edcb4ae5e88c4bdf02e721b")
    cohort, reader = bind_cohort(root)
    original, proof = observer.render()
    backend = original[observer.BACKEND]
    if (proof["generated_backend"] != pin(backend) or pin(backend) != dict(bytes=54503, SHA256=
        "9948ead9819aab24a374b40beaf0312e1c2d530faf60cdcba06ca2238050b010")
            or pin(original[observer.HELPER])["SHA256"] != "7290d4e74d16a5effee3e61837c82e9d81ffdf35290c44d92446c39e4a815a5b"):
        raise ValueError("EXACT_PUBLISHED_NATIVE_CACHE_ROUTE")
    original[observer.BACKEND] = add_first_observations(backend.decode()).encode()
    original["generation/src/gencuda/backends/surface_inputs.py"] = reader
    cli = original[CLI].decode()
    cli = once(cli, '    if args.dry_run:\n', """    if args.command == "train" and spec.name == "stable-fast-3d" and "sf3d_surface" in config:
        from .backends.first_positive_material import enter, require
        require(not args.dry_run and args.weights and not args.model_root,
                "SOURCE_ONLY_RENDERER_REQUIRED_UNTIL_AUTHORIZED_ORIGINAL_WEIGHTS")
        prospective = Path(args.output_root).expanduser().resolve() / spec.name / args.command / args.run_name
        enter(Path(args.weights), config, prospective, cards=parse_cards(args.cards))
    if args.dry_run:
""")
    original[CLI] = cli.encode()
    original[HELPER] = (HERE / "step_gate.py").read_bytes()
    for name, raw in original.items():
        ast.parse(raw, filename=name, feature_version=(3, 10))
    return original, dict(original_native_validation=True, planned_cache_rows=2, planned_optimizer_updates=1,
                          desired_original_weight_files=weights["source_files"], actual_original_weight_files_read=0,
                          pending_original_admission_prior_readback_SHA256=
                              "86c46d59d9fe1d71115d84d592eba805ea862399c02afcc7dfad08d20c01537d",
                          authorized_weight_stage=False, GPU_GO=False, training_ready=False,
                          planned_train_groups=[row["group"] for row in cohort["train"]])


def add_first_observations(source):
    source = once(source, '    atlas = load_surface(config)\n', '''    from . import first_positive_material as first_update
    first_update.enter(weights, config, output_dir, cards=config["cards"])
    atlas = load_surface(config)
''')
    source = once(source, '        del surface_cache_cpu\n', '''        del surface_cache_cpu
    first_update.cache_precondition(surface_cache_observer)
    positive_receipt = None
''')
    source = once(source, '        nonlocal optimizer_progress\n        batch =', '''        nonlocal optimizer_progress, positive_receipt
        batch =''')
    source = once(source, '        optimizer.step()\n', '''        loss_observed = float(loss.detach().cpu())
        preclip_norm_observed = float(grad_norm.detach().cpu())
        actual_lr = first_update.validate_before(step, optimizer, torch, named_parameters, loss_observed, preclip_norm_observed)
        first_update.require(positive_receipt is None and adapter_sha_before == _parameter_sha(named_parameters),
                             'ONE_IMMUTABLE_NATIVE_FIRST_UPDATE_BOUNDARY')
        optimizer.step()
''')
    source = once(source, '        backward_seconds = perf_counter() - backward_started\n', '''        first_update.require(all(bool(torch.isfinite(parameter.detach()).all().item()) for _, parameter in named_parameters),
                             'FINITE_MATERIAL_HEADS_AFTER_REAL_OPTIMIZER_RETURN')
        positive_receipt = first_update.update_return(output_dir, adapter_sha_before, _parameter_sha(named_parameters),
                                                       optimizer, named_parameters, optimizer_progress,
                                                       loss_observed, preclip_norm_observed, actual_lr)
        backward_seconds = perf_counter() - backward_started
''')
    needle = "    return {'artifacts': artifacts, 'logs': [{'path': str(step_log), 'sha256': sha256_path(step_log)}]"
    source = once(source, needle, '''    first_update.require(positive_receipt is not None and len(measured_steps) == 1,
                         'ACTUAL_COMPLETE_ONE_UPDATE_BEFORE_CHECKPOINT_RECEIPT')
    first_update.checkpoint_return(output_dir, checkpoint_20, sha256_path(checkpoint_20), positive_receipt)
''' + needle)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=REAL)
    parser.add_argument("--source-output", type=Path)
    args = parser.parse_args()
    overlay, result = render(args.cohort)
    result["files"] = {name: pin(raw) for name, raw in overlay.items()}
    if args.source_output is not None:
        out = args.source_output.resolve()
        out.mkdir(mode=0o700)
        for name, raw in overlay.items():
            rel = PurePosixPath(name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError("UNSAFE_SOURCE_MEMBER")
            file = out.joinpath(*rel.parts)
            file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with file.open("xb") as stream:
                stream.write(raw)
        with (out / "OVERLAY_FILES.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, sort_keys=True)
            stream.write("\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
