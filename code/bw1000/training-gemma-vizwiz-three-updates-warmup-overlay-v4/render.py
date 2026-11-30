"""Render one pinned VizWiz warmup observer over the qualified 401-file tree."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType


HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "training-gemma-vizwiz-three-updates-neutral-cwd-v3/render.py"
V3_SOURCE = "fd0153f7c0e23c0418fda3bb532afc22972097f5135265193a61a1995ca6bd4a"
V3_MANIFEST = "ffda43967b33dbe6de8a5634ed1590d205f2430a4516cad99009c36cf798e35b"
V3_COMPUTE = "ae92d5818b7bb8e5c2ea0323d58a93170ae5a9f2069c19e9a66065ec1e5e61a6"
WARMUP = HERE.parent / "training-gemma-vizwiz-native-warmup-v1/render.py"
WARMUP_SOURCE = "7b8823de11087f1f229d063c17f06f5b42f44d8cdff0611b2a758bb6a5c26e21"
OBSERVER = "vizwiz3_runtime_observer.py"
OBS_SHA = "4a50356aa3ccf72a624bba9e65f586d99270bb0e4a35f05ae58604e7e6f562dc"
OBS_BYTES = 13884
OLD_OBSERVER = "1c1751d9fa8b2c1e39b435e4d3bf40fb2e54e6c2d58ccd85acfb35a4a8104749"
WARM_REQUEST = "44493b14c2484b5ea90342867cd89604"
WARM_INDEPENDENT_REQUEST = "483f68494e454faaab95d0ca274dc3e8"
WARM_INDEPENDENT_SHA = "960d7ff29d76477e187e89b20e5a0416ed0f0acd8f38c5de6b1209efdea7e04b"
WARM_WORKER = "11b6ab53ab7a5d831a5433878312a755d3622ed2366ab811e5e20bb28545bf59"
WARM_SOURCE_MANIFEST = "90460e11b49c488767eefb76daf7dcdc12fe1479d912dd706e1d834d853eb163"
WARM_ROW = ["1103606.6155", "vizwiz-native-warmup-cpu-44493b14c248", "COMPLETED", "0:0", "12",
            "f13r1n12", "cpu=2,mem=8G,node=1", "2026-11-30T14:13:19", "2026-11-30T14:13:31"]


def tag(raw):
    return dict(bytes=len(raw), SHA256=sha256(raw).hexdigest())


def wire(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def load(path, wanted):
    raw = path.read_bytes()
    if tag(raw)["SHA256"] != wanted:
        raise ValueError("EXACT_PUBLISHED_PREDECESSOR")
    module = ModuleType(path.stem)
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def once(text, before, after):
    if text.count(before) != 1:
        raise ValueError("EXACT_V4_DERIVATION_ANCHOR: " + before[:60])
    return text.replace(before, after, 1)


def package():
    v3 = load(V3, V3_SOURCE)
    files, compute, digest = v3.render()
    if (compute, digest) != (V3_COMPUTE, V3_MANIFEST):
        raise ValueError("EXACT_ACTUAL_V3_BASE_BYTES")
    obs = load(WARMUP, WARMUP_SOURCE).overlay()
    if tag(obs) != dict(bytes=OBS_BYTES, SHA256=OBS_SHA):
        raise ValueError("EXACT_ACTUAL_6155_QUALIFIED_OBSERVER")
    files["overlay/" + OBSERVER] = obs
    worker = files["compute/worker.py"].decode()
    worker = once(worker, "FRAMEWORK = Path", f'OBSERVER_SHA = "{OBS_SHA}"\nFRAMEWORK = Path')
    worker = once(worker, """    for name, pin in members.items():
        path = RUNTIME / name
        readonly(path)
        exact_file(path, pin)""", f"""    for name, pin in members.items():
        path = RUNTIME / name
        readonly(path)
        if name == "{OBSERVER}":
            need(pin["SHA256"] == "{OLD_OBSERVER}", "EXACT_BASELINE_OBSERVER_PROVENANCE")
            exact_file(path, dict(bytes={OBS_BYTES}, SHA256=OBSERVER_SHA))
        else:
            exact_file(path, pin)""")
    worker = once(worker, "readonly_overlays=overlay_count, actual_visible_PCI=pci, caches=caches,",
                  "readonly_overlays=overlay_count, observer_SHA256=OBSERVER_SHA, actual_visible_PCI=pci, caches=caches,")
    worker = once(worker, "authority_alias=str(AUTHORITY_ALIAS), disjoint_authority_readonly=True,",
                  "authority_alias=str(AUTHORITY_ALIAS), disjoint_authority_readonly=True,\n"
                  "                                  observer_SHA256=OBSERVER_SHA,")
    files["compute/worker.py"] = worker.encode()
    manifest = json.loads(files["compute/SOURCE_FILES.json"])
    manifest["worker.py"] = tag(files["compute/worker.py"])
    files["compute/SOURCE_FILES.json"] = wire(manifest)
    active = tag(files["compute/SOURCE_FILES.json"])["SHA256"]
    strings = {key: globals()[key] for key in ("OBS_SHA", "OBS_BYTES", "WARM_REQUEST", "WARM_INDEPENDENT_REQUEST",
               "WARM_INDEPENDENT_SHA", "WARM_WORKER", "WARM_SOURCE_MANIFEST", "WARM_ROW")}
    text = files["keeper.py"].decode()
    text = once(text, f'COMPUTE_SHA = "{V3_COMPUTE}"', f'COMPUTE_SHA = "{active}"')
    text = once(text, "def need(ok, reason):", "\n".join(f"{k} = {v!r}" for k, v in strings.items()) +
                f'\nOBSERVER = HERE / "overlay/{OBSERVER}"\n' + "\n\ndef need(ok, reason):")
    text = once(text, "def grant_gate(value, release_pin, manifest_sha, now):",
                (HERE / "keeper.inc.py").read_text(encoding="utf-8") +
                "\n\n\ndef grant_gate(value, release_pin, manifest_sha, now):")
    text = once(text, 'return "gemma-vizwiz-native-three-cwd-v3-" + request[:12]',
                'return "gemma-vizwiz-native-three-warmup-v4-" + request[:12]')
    text = once(text, 'request not in (OLD_SCOPE, NEUTRAL_REQUEST), "EXACT_FRESH_V3_VIZWIZ_REQUEST_UUID"',
                'request not in (OLD_SCOPE, NEUTRAL_REQUEST, WARM_REQUEST, "c96ef5de64904da7a94590da15e57ff6"), '
                '"EXACT_FRESH_V4_VIZWIZ_REQUEST_UUID"')
    text = once(text, "def preflight():\n    result", "def preflight():\n    warmup_actual()\n    result")
    text = once(text, '    need(set(members) == expected, "EXACT_KEEPER_SOURCE_CLOSURE")',
                f'    expected.add("overlay/{OBSERVER}")\n'
                '    need(set(members) == expected, "EXACT_KEEPER_SOURCE_CLOSURE")')
    text = once(text, '              (root, str(root), "rw"), (authority_root(request), str(AUTHORITY_ALIAS), "ro")]',
                f'              (OBSERVER, "/vizwiz-framework/vlm/runtime/{OBSERVER}", "ro"),\n'
                '              (root, str(root), "rw"), (authority_root(request), str(AUTHORITY_ALIAS), "ro")]')
    text = once(text, 'data["request"] == request and HEX.fullmatch(data["config_SHA256"])',
                'data["request"] == request and data["observer_SHA256"] == OBS_SHA and HEX.fullmatch(data["config_SHA256"])')
    text = once(text, "    actual_alias_result()\n    controller = configure_controller(base, request)",
                "    actual_alias_result()\n"
                '    proof_pin = grant["overlay_preflight_SHA256"]\n'
                '    proof_raw = read(args.overlay_proof, 65536, proof_pin, private=True)\n'
                '    overlay = qualify_overlay(document(args.overlay_proof, signature=proof_pin, private=True), request)\n'
                "    controller = configure_controller(base, request)")
    text = once(text, "        holder, pci, followup, former_boot = release_chain(release, request, terminal, time.time())",
                """        holder, pci = holder_after_overlay(release, request, terminal, overlay, time.time())
        followup, former_boot = (), None
        require_qualification_accounting(clock, overlay)""")
    text = once(text, '        dispatch = dict(request=request, epoch=clock.epoch,',
                '''        with (authority / "overlay-proof.json").open("xb") as out:
            out.write(proof_raw)
            out.flush()
            os.fsync(out.fileno())
        dispatch = dict(request=request, epoch=clock.epoch,''')
    text = once(text, "            check_followup_accounting(clock, followup)",
                "            require_qualification_accounting(clock, overlay)")
    text = once(text, "                        followup_accounting=list(followup), former_boot=former_boot,",
                """                        followup_accounting=list(followup), former_boot=former_boot,
                        overlay_preflight_SHA256=proof_pin, overlay_preflight_row=overlay,
                        observer_SHA256=OBS_SHA, warmup_independent_SHA256=WARM_INDEPENDENT_SHA,""")
    text = once(text, """    matched_holder, pci, followup, former_boot = release_chain(
        recorded, args.request, base.slurm_accounting.is_terminal, time.time())
    need(list(followup) == dispatch["followup_accounting"] and former_boot == dispatch["former_boot"],
         "INDEPENDENT_EXACT_FOLLOWUP_CUSTODY_BRANCH")""",
                """    proof = document(authority_root(args.request) / "overlay-proof.json",
                     signature=dispatch["overlay_preflight_SHA256"], private=True)
    overlay = qualify_overlay(proof, args.request)
    need(overlay == dispatch["overlay_preflight_row"], "INDEPENDENT_EXACT_OVERLAY_PROBE")
    matched_holder, pci = holder_after_overlay(recorded, args.request, base.slurm_accounting.is_terminal, overlay, time.time())
    followup = ()
    need(dispatch["observer_SHA256"] == OBS_SHA and dispatch["warmup_independent_SHA256"] == WARM_INDEPENDENT_SHA,
         "INDEPENDENT_EXACT_V4_OBSERVER_AND_WARMUP")""")
    text = once(text, "    wanted = [PREFLIGHT_ROW, NEUTRAL_ROWS[-1], *(followup or (holder,)), *phases.values()]",
                """    warmup_actual()
    require_qualification_accounting(clock, overlay)
    wanted = [PREFLIGHT_ROW, NEUTRAL_ROWS[-1], WARM_ROW, overlay, holder, *phases.values()]""")
    text = once(text, '    for name in ("verify-stage", "run", "pre", "gpu", "post", "readback"):',
                '    for name in ("verify-stage", "preview-overlay", "run", "pre", "gpu", "post", "readback"):')
    text = once(text, '        if name == "run":\n            child.add_argument("--alias-proof", required=True, type=Path)',
                '''        if name == "preview-overlay":
            child.add_argument("--request", required=True)
            child.add_argument("--fixture-authority-sha", required=True)
            child.add_argument("--fixture-pre-sha", required=True)
        if name == "run":
            child.add_argument("--overlay-proof", required=True, type=Path)
            child.add_argument("--alias-proof", required=True, type=Path)''')
    text = once(text, '    base = base_modules()\n    if args.mode == "gpu":',
                '''    if args.mode == "preview-overlay":
        preflight()
        print(json.dumps(dict(exec_argv=overlay_argv(args.request, args.fixture_authority_sha, args.fixture_pre_sha),
                              label="vizwiz-warmup-overlay-preflight-" + args.request[:12], GPU_GO=False)))
        return 0
    base = base_modules()
    if args.mode == "gpu":''')
    files["keeper.py"] = text.encode()
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    del files["SOURCE_FILES.json"]
    files["SOURCE_FILES.json"] = wire({name: tag(raw) for name, raw in files.items()})
    return files, active, tag(files["SOURCE_FILES.json"])["SHA256"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    files, compute, final = package()
    args.out.mkdir(mode=0o700)
    for name, raw in files.items():
        target = args.out / name
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(raw)
    print(json.dumps(dict(manifest_SHA256=final, compute_manifest_SHA256=compute,
                          files=len(files) - 1, observer_SHA256=OBS_SHA, GPU_GO=False), sort_keys=True))


if __name__ == "__main__":
    main()
