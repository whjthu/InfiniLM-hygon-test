"""Derive the smallest complete CP4 keeper overlay from the exact .6289 v5 runtime."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
CP4 = HERE.parent / "training-gemma-vizwiz-cp3-resume4-v1"
V5_SHA = "784b131612974cdc174290b86ad53468ac0b5cce3b6a3a059568be1533e4ffb3"
CP4_SHA = "a19c21067c3cca097679572c85d0d94d3acbab40c721604294f325a2912a8f60"
OLD_COMPUTE = "845d6cd889ff89d2e99940e5b32e81a2b1498ecbfc931405c8bde4c8ae454b6b"
OLD_SCOPE = "training-gemma-vizwiz-native-three-"
NEW_SCOPE = "training-gemma-vizwiz-cp3-resume4-"
NEW_LABEL = "gemma-vizwiz-cp3-resume4-"
EXTRAS = {"freeze_inputs.py", "cp4_gate.py", "cp4_reduce.py", "launch_bind.py"}


def pin(raw):
    return dict(bytes=len(raw), SHA256=sha256(raw).hexdigest())


def wire(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def verified(root, expected):
    raw = (root / "SOURCE_FILES.json").read_bytes()
    if pin(raw)["SHA256"] != expected:
        raise ValueError("EXACT_FROZEN_ORIGINAL_MANIFEST")
    manifest = json.loads(raw)
    files = {key: (root / key).read_bytes() for key in manifest}
    if any(pin(raw) != manifest[name] for name, raw in files.items()):
        raise ValueError("EXACT_FROZEN_ORIGINAL_BYTES")
    return files


def one(text, old, new):
    if text.count(old) != 1:
        raise ValueError("EXACT_CP4_RENDER_ANCHOR " + old[:80])
    return text.replace(old, new, 1)


def worker(text, overlays):
    text = one(text, "import private_cache", "import private_cache\nimport cp4_gate\nfrom launch_bind import resume_bind")
    text = one(text, 'PYTHONPATH = "/minicpm-transformers:', f"CP4_PINS = {overlays!r}\nPYTHONPATH = \"/minicpm-transformers:")
    original_files = 'FILES = {"worker.py", "reduce.py", "private_cache.py", "snapshot.py", "continuous-plan.json", "MODEL_BINDING.json"}'
    text = one(text, original_files, original_files + f" | set({sorted(EXTRAS)!r})")
    text = text.replace(OLD_SCOPE, NEW_SCOPE)
    text = one(text, "    need(\"vlm/runtime/swift_entry.py\" in original", """    for name, pin in CP4_PINS.items():
        path = RUNTIME / name
        readonly(path)
        exact_file(path, pin)
    need("vlm/runtime/swift_entry.py" in original""")
    text = one(text, "return contract, config, plan, len(overlays)", "return contract, config, plan, len(overlays) + len(CP4_PINS)")
    text = one(text, '''    config_path = attempt / "witness-config.json"
    config_pin = write(config_path, config)
    approved_config(config_path, config_pin, grant["request"], contract)
    argv, plan_env = rebind(plan, attempt / "train", grant["port"])''', '''    original_config = attempt / "original-v5-config.json"
    original_pin = write(original_config, config)
    approved_config(original_config, original_pin, grant["request"], contract)
    frozen_input_sha = grant["resume4_inputs_SHA256"]
    frozen_skip_sha = grant["accelerate_skip_SHA256"]
    cp4_gate.mounted(frozen_input_sha, grant["request"], full=True)
    cp4_gate.source_accelerate(frozen_skip_sha)
    check()
    argv, plan_env = rebind(plan, attempt / "train", grant["port"])
    argv, plan_env, config = resume_bind(argv, plan_env, config, str(cp4_gate.BINDING), frozen_input_sha, frozen_skip_sha)
    config_path = attempt / "witness-config.json"
    config_pin = write(config_path, config)''')
    text = one(text, "observer_SHA256=OBSERVER_SHA, actual_visible_PCI=pci",
               'observer_SHA256=CP4_PINS["vizwiz_cp4_observer.py"]["SHA256"], resume4_inputs_SHA256=frozen_input_sha, actual_visible_PCI=pci')
    text = one(text, "planned_rank_forward_occurrences=96, planned_optimizer_updates=3,",
               "planned_rank_forward_occurrences=32, planned_optimizer_updates=1,")
    text = one(text, "planned_native_checkpoint=3", "planned_native_checkpoint=4")
    text = one(text, '    mount.add_argument("--probe-request", required=True)',
               '    mount.add_argument("--probe-request", required=True)\n    mount.add_argument("--binding-sha", required=True)')
    text = one(text, '        if args.command == "verify-authority-mount":\n            print(json.dumps(dict(passed=True,',
               '''        if args.command == "verify-authority-mount":
            step = site()
            bound = cp4_gate.mounted(args.binding_sha, full=True)
            skip_pin = cp4_gate.native_accelerate()
            print(json.dumps(dict(passed=True, actual_step=step, resume4_inputs_SHA256=args.binding_sha,
                                  accelerate_skip_SHA256=skip_pin, binding_request=bound["request"], CP3_files=17,''')
    text = one(text, "observer_SHA256=OBSERVER_SHA,\n                                  output_writable",
               'observer_SHA256=CP4_PINS["vizwiz_cp4_observer.py"]["SHA256"],\n                                  output_writable')
    return text


def keeper(text, compute_sha, overlays):
    text = one(text, OLD_COMPUTE, compute_sha)
    text = one(text, 'CALLBACK = HERE / "overlay/gemma_vizwiz_three_updates.py"',
               'CALLBACK = HERE / "overlay/gemma_vizwiz_three_updates.py"\n'
               f'CP4_OBS_SHA = {overlays["vizwiz_cp4_observer.py"]["SHA256"]!r}\n\n'
               + (HERE / "keeper.inc.py").read_text(encoding="utf-8").rstrip())
    text = one(text, 'return RESULTS / ("' + OLD_SCOPE + '" + request)', 'return RESULTS / ("' + NEW_SCOPE + '" + request)')
    text = one(text, 'return "gemma-vizwiz-native-three-persistent-cp3-v5-" + request[:12]',
               'return "' + NEW_LABEL + '" + request[:12]')
    text = one(text, '"d4acd2c749c44865aa6a46c12286513b"), "EXACT_FRESH_V5_VIZWIZ_REQUEST_UUID")',
               '"d4acd2c749c44865aa6a46c12286513b", "9ce4db7d49844b228f511f863a9c8f5b"), "EXACT_FRESH_CP4_REQUEST_UUID")')
    text = one(text, '    changed = {"worker.py", "reduce.py"}',
               f'    changed = {{"worker.py", "reduce.py"}} | set({sorted(EXTRAS)!r})')
    text = one(text, 'and all(manifest[n] != original[n] for n in changed), "EXACT_V5_NATIVE_COMPANIONS")',
               'and all(manifest[n] != original[n] for n in {"worker.py", "reduce.py"}), "EXACT_CP4_NATIVE_COMPANIONS")')
    # v5 reduce.py changed from the original 6128 compute baseline and is still used for configuration admission.
    text = one(text, '"continuous-plan.json"}, "EXACT_INSTALLED_SIX_COMPUTE_MEMBERS")',
               f'"continuous-plan.json"}} | set({sorted(EXTRAS)!r}), "EXACT_INSTALLED_CP4_COMPUTE_MEMBERS")')
    text = one(text, "def qualify_overlay(proof, request):", "def qualify_overlay(proof, request, binding_sha, skip_sha=None):")
    text = one(text, '''    need(UUID.fullmatch(probe) and probe != request''',
               '''    observed_skip = worker["accelerate_skip_SHA256"]
    need(HEX.fullmatch(binding_sha) and HEX.fullmatch(observed_skip) and (skip_sha is None or observed_skip == skip_sha)
         and worker["resume4_inputs_SHA256"] == binding_sha and worker["binding_request"] == request,
         "EXACT_NEW_ZERO_GRES_CP3_AND_ACTUAL_ACCELERATE_PROOF")
    need(UUID.fullmatch(probe) and probe != request''')
    text = one(text, '''input_binding_SHA256=INPUT_SHA, observer_SHA256=OBS_SHA, verified_overlays=5,
                        actual_model_loads''',
               '''input_binding_SHA256=INPUT_SHA, observer_SHA256=CP4_OBS_SHA, verified_overlays=9,
                        resume4_inputs_SHA256=binding_sha, accelerate_skip_SHA256=observed_skip,
                        binding_request=request, CP3_files=17, actual_step=row[0], actual_model_loads''')
    text = text.replace("vizwiz-cp3-overlay-preflight-", "vizwiz-cp4-overlay-preflight-")
    text = one(text, 'int(NUMBERED.fullmatch(row[0])[1]) > 6155', 'int(NUMBERED.fullmatch(row[0])[1]) > 6291')
    text = one(text, ">= 6146, \"EXACT_CURRENT_6146_OR_LATER_OWNED_HOLDER\"", "> 6291, \"EXACT_LATER_THAN_ORIGINAL_CP3_OWNED_HOLDER\"")
    text = one(text, "def overlay_argv(request, fixture_authority, fixture_pre):",
               "def overlay_argv(request, fixture_authority, fixture_pre, binding, binding_sha):")
    text = one(text, "argv = mount_args(request, fixture_authority, fixture_pre)",
               "bound = cp4_binding(binding, binding_sha)\n"
               '    need(request != bound["request"], "EXACT_DIFFERENT_OVERLAY_PREFLIGHT_REQUEST")\n'
               "    argv = mount_args(request, fixture_authority, fixture_pre, binding)")
    text = one(text, "fixture_authority, \"--pre-sha\", fixture_pre])",
               "fixture_authority, \"--pre-sha\", fixture_pre, \"--binding-sha\", binding_sha])")
    text = one(text, '    need(set(members) == expected, "EXACT_KEEPER_SOURCE_CLOSURE")',
               '    expected.update("overlay/" + name for name in CP4_OVERLAYS)\n'
               f'    expected.update("compute/" + name for name in {sorted(EXTRAS)!r})\n'
               '    expected.add("read_cp4.py")\n    need(set(members) == expected, "EXACT_KEEPER_SOURCE_CLOSURE")')
    text = one(text, "def mount_args(request, run_sha, pre_sha):", "def mount_args(request, run_sha, pre_sha, cp4_inputs):")
    text = one(text, '              (root, str(root), "rw"), (authority_root(request), str(AUTHORITY_ALIAS), "ro")]',
               '              (root, str(root), "rw"), (authority_root(request), str(AUTHORITY_ALIAS), "ro"),\n'
               '              (CP3, "/vizwiz-cp3", "ro"), (cp4_inputs, CP4_INPUT_ALIAS, "ro")]\n'
               '    mounts.extend((HERE / "overlay" / name, "/vizwiz-framework/vlm/runtime/" + name, "ro") for name in CP4_OVERLAYS)')
    text = one(text, "argv = mount_args(args.request, run_sha, run[\"pre_SHA256\"])",
               'binding = Path(run["resume4_inputs_path"])\n    cp4_binding(binding, run["resume4_inputs_SHA256"], args.request)\n'
               '    argv = mount_args(args.request, run_sha, run["pre_SHA256"], binding)')
    text = one(text, 'b"gemma_vizwiz_three_updates_witness" in args_bytes', 'b"gemma_vizwiz_resume4_witness" in args_bytes')
    return flows(text)


def flows(text):
    start, end = text.index("def reducer("), text.index("def run(args, base):")
    text = text[:start] + (HERE / "reducer.inc.py").read_text(encoding="utf-8") + "\n\n" + text[end:]
    text = one(text, '    request = grant_gate(grant, args.release_sha, args.manifest_sha, time.time())',
               '''    request = grant_gate(grant, args.release_sha, args.manifest_sha, time.time())
    cp4_binding(args.binding, args.binding_sha, request)
    skip_sha = grant["accelerate_skip_SHA256"]
    need(HEX.fullmatch(skip_sha) and args.binding_sha == grant["resume4_inputs_SHA256"], "EXACT_NEW_ROOT_CP4_PINS")''')
    text = one(text, 'overlay = qualify_overlay(document(args.overlay_proof, signature=proof_pin, private=True), request)',
               'overlay = qualify_overlay(document(args.overlay_proof, signature=proof_pin, private=True), request, args.binding_sha, skip_sha)')
    text = one(text, '        holder, pci = holder_after_overlay(release, request, terminal, overlay, time.time())',
               '        cp3_history(clock)\n        holder, pci = holder_after_overlay(release, request, terminal, overlay, time.time())')
    text = one(text, 'observer_SHA256=OBS_SHA, warmup_independent_SHA256=WARM_INDEPENDENT_SHA,',
               'observer_SHA256=CP4_OBS_SHA, warmup_independent_SHA256=WARM_INDEPENDENT_SHA,\n'
               '                        resume4_inputs_path=str(args.binding), resume4_inputs_SHA256=args.binding_sha, accelerate_skip_SHA256=skip_sha,')
    text = one(text, 'mount_args(request, "0"*64, "1"*64)', 'mount_args(request, "0"*64, "1"*64, args.binding)')
    text = one(text, 'holder_release_SHA256=args.release_sha,\n                          port=grant["port"]',
               'holder_release_SHA256=args.release_sha, resume4_inputs_path=str(args.binding),\n'
               '                          resume4_inputs_SHA256=args.binding_sha, accelerate_skip_SHA256=skip_sha,\n'
               '                          port=grant["port"]')
    text = one(text, 'argv = mount_args(request, run_sha, native["pre_SHA256"])',
               'argv = mount_args(request, run_sha, native["pre_SHA256"], args.binding)')
    text = one(text, 'evidence["reduction"] = reducer(root, request, clock)',
               'evidence["reduction"] = reducer(root, request, clock, args.binding, args.binding_sha)')
    text = one(text, 'ranks_planned=8, forwards_planned=96, updates_planned=3,',
               'ranks_planned=8, forwards_planned=32, updates_planned=1,')
    text = one(text, '    overlay = qualify_overlay(proof, args.request)',
               '    cp4_binding(Path(dispatch["resume4_inputs_path"]), dispatch["resume4_inputs_SHA256"], args.request)\n'
               '    overlay = qualify_overlay(proof, args.request, dispatch["resume4_inputs_SHA256"], dispatch["accelerate_skip_SHA256"])')
    text = one(text, 'dispatch["observer_SHA256"] == OBS_SHA', 'dispatch["observer_SHA256"] == CP4_OBS_SHA')
    text = one(text, '    wanted = [PREFLIGHT_ROW, NEUTRAL_ROWS[-1], WARM_ROW, overlay, holder, *phases.values()]',
               '    cp3_history(clock)\n    wanted = [PREFLIGHT_ROW, NEUTRAL_ROWS[-1], WARM_ROW, overlay, holder, *phases.values()]')
    text = one(text, 'reduced["planned_forward_occurrences"] == 96 and reduced["planned_optimizer_boundaries"] == 3',
               'reduced["planned_forward_occurrences"] == 32 and reduced["planned_optimizer_boundaries"] == 1')
    text = one(text, 'return dict(request=args.request, exact_accounting=phases, GPU_attempted=final["GPU_attempted"],',
               'return dict(request=args.request, exact_accounting=phases, GPU_attempted=final["GPU_attempted"],\n'
               '                resume4_inputs_SHA256=dispatch["resume4_inputs_SHA256"],')
    text = one(text, '("verify-stage", "preview-overlay", "run", "pre", "gpu", "post", "readback")',
               '("verify-stage", "prepare-preview", "preview-overlay", "run", "pre", "gpu", "post", "readback")')
    text = one(text, 'if name in ("pre", "gpu", "post", "readback"):',
               'if name in ("pre", "gpu", "post", "readback", "prepare-preview"):')
    text = one(text, '        if name == "preview-overlay":\n            child.add_argument("--request", required=True)',
               '        if name in ("run", "preview-overlay", "prepare-preview"):\n            child.add_argument("--binding", type=Path, required=True)\n'
               '            child.add_argument("--binding-sha", required=True)\n'
               '        if name == "preview-overlay":\n            child.add_argument("--request", required=True)')
    text = one(text, '    if args.mode == "preview-overlay":',
               '    if args.mode == "prepare-preview":\n        preflight()\n'
               '        print(json.dumps(prepare_preview(args), sort_keys=True))\n        return 0\n'
               '    if args.mode == "preview-overlay":')
    text = one(text, 'overlay_argv(args.request, args.fixture_authority_sha, args.fixture_pre_sha)',
               'overlay_argv(args.request, args.fixture_authority_sha, args.fixture_pre_sha, args.binding, args.binding_sha)')
    return text


def render(v5, out):
    files = verified(v5, V5_SHA)
    source = verified(CP4, CP4_SHA)
    original = runpy.run_path(str(CP4 / "render.py"))
    plugins = {"gemma_vizwiz_resume4.py": source["callback.py"], "vizwiz_cp4_resume_runtime.py": source["resume_runtime.py"],
               "vizwiz_cp4_inputs.py": source["freeze_inputs.py"],
               "vizwiz_cp4_observer.py": original["observer"](files["overlay/vizwiz3_runtime_observer.py"])}
    overlays = {name: pin(raw) for name, raw in sorted(plugins.items())}
    files.update({f"overlay/{name}": raw for name, raw in plugins.items()})
    reader = source["read_cp4.py"].decode()
    reader = one(reader, 'and gpu[6] == "cpu=64,gres/dcu=8,mem=224000M,node=1"\n         and post[6] == "cpu=2,mem=4G,node=1"',
                 'and gpu[6] in {"cpu=64,gres/dcu=8,mem=224000M,node=1", "cpu=64,gres/dcu=8,mem=218.75G,node=1"}\n'
                 '         and post[6] in {"cpu=2,mem=4G,node=1", "cpu=2,mem=4096M,node=1"}')
    reader = one(reader, '    gpu, post = terminal(read(args.terminal, args.terminal_sha), args.request, step)',
                 '    term = read(args.terminal, args.terminal_sha)\n'
                 '    need(term["resume4_inputs_SHA256"] == args.binding_sha and term["native_training_contract_passed"] is True,\n'
                 '         "EXACT_HOST_RECONCILED_SCOPE_AND_BINDING")\n'
                 '    gpu, post = terminal(term, args.request, step)')
    files["read_cp4.py"] = reader.encode()
    for name in EXTRAS:
        files[f"compute/{name}"] = source[name] if name in source else (HERE / name).read_bytes()
    files["compute/worker.py"] = worker(files["compute/worker.py"].decode(), overlays).encode()
    files["compute/SOURCE_FILES.json"] = wire({key.split("/", 1)[1]: pin(raw) for key, raw in files.items()
                                              if key.startswith("compute/") and not key.endswith("SOURCE_FILES.json")})
    compute = pin(files["compute/SOURCE_FILES.json"])["SHA256"]
    files["keeper.py"] = keeper(files["keeper.py"].decode(), compute, overlays).encode()
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    manifest = wire({name: pin(raw) for name, raw in files.items()})
    out.mkdir(mode=0o700)
    for name, raw in {**files, "SOURCE_FILES.json": manifest}.items():
        path = out / name
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
    return dict(compute_SHA256=compute, manifest_SHA256=pin(manifest)["SHA256"], members=len(files), GPU_GO=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v5", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.v5, args.out), sort_keys=True))
