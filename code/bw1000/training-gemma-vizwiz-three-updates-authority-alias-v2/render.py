"""Render the already verified VizWiz science with a separate authority mount."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
WORKER_DIR = SOURCE / "training-gemma-vizwiz-three-updates-compute-v1"
KEEPER_DIR = SOURCE / "training-gemma-vizwiz-three-updates-keeper-v1"
WORKER_MF = "7cc9ce5ac8db1fa62905201bd9759cc4706651aef0be8718087fdcec6cce6071"
KEEPER_MF = "6fb64d5983d253735a01b5d3715e00be0ea9ca9e3ecb5504b143380b8192a9ee"
TRACE = "c4c63e2a84f25775f3bbae3f1d329165f26430016117ccc0b69e63368806a27d"
ORIGINAL_TERMINAL = "576dc5c0173f3d82043104dda027cd760804b7ca443bfa5748e11d7e35f02ac6"
OLD_SCOPE = "3be0c77fe59a44adb42fc85136657f6e"
AUTHORITY_GUEST = "/vizwiz-authority"


def need(ok, code):
    if not ok:
        raise ValueError(code)


def tag(raw):
    return dict(bytes=len(raw), SHA256=sha256(raw).hexdigest())


def wire(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def original(folder, want):
    raw = (folder / "SOURCE_FILES.json").read_bytes()
    need(tag(raw)["SHA256"] == want, "EXACT_ORIGINAL_PUBLISHED_MANIFEST")
    members = json.loads(raw)
    data = {name: (folder / name).read_bytes() for name in members}
    need(all(tag(blob) == members[name] for name, blob in data.items()), "EXACT_ORIGINAL_PUBLISHED_MEMBERS")
    return data


def swap(text, before, after, count=1):
    need(text.count(before) == count, "EXACT_ORIGINAL_PATCH_ANCHOR")
    return text.replace(before, after)


def worker(source):
    text = source.decode()
    text = swap(text, 'FRAMEWORK = Path("/vizwiz-framework")',
                'FRAMEWORK = Path("/vizwiz-framework")\nAUTHORITY_ALIAS = Path("/vizwiz-authority")')
    text = swap(text, 'def run(args):', '''def logical_authority(root):
    return root.with_name(root.name + "-authority")


def authority_mount(root, logical, actual_authority, actual_pre):
    need(actual_authority == AUTHORITY_ALIAS / "authority.json" and actual_pre == AUTHORITY_ALIAS / "pre.json"
         and logical == logical_authority(root) and not os.path.lexists(root / "authority"),
         "EXACT_DISJOINT_SCOPE_AUTHORITY_PATHS")
    readonly(AUTHORITY_ALIAS)
    readonly(actual_authority)
    readonly(actual_pre)
    if os.path.lexists(logical):
        for observed, alias in ((logical, AUTHORITY_ALIAS), (logical / "authority.json", actual_authority),
                                (logical / "pre.json", actual_pre)):
            readonly(observed)
            a, b = observed.lstat(), alias.lstat()
            need((a.st_dev, a.st_ino) == (b.st_dev, b.st_ino), "EXACT_VISIBLE_AUTHORITY_ALIAS_INODE")
    need(root.resolve(strict=True) == root and not (os.statvfs(root).f_flag & os.ST_RDONLY),
         "EXACT_SEPARATE_WRITABLE_OUTPUT_ROOT")


def run(args):''')
    text = swap(text, '''    readonly(args.authority)
    readonly(args.pre)
    grant, _ = load(args.authority, 16384, args.authority_sha)''', '''    need(args.authority == AUTHORITY_ALIAS / "authority.json" and args.pre == AUTHORITY_ALIAS / "pre.json",
         "EXACT_DECLARED_GUEST_AUTHORITY_ARGUMENTS")
    readonly(AUTHORITY_ALIAS)
    readonly(args.authority)
    readonly(args.pre)
    grant, _ = load(args.authority, 16384, args.authority_sha)''')
    text = swap(text, '''    need(args.authority.parent == args.pre.parent == root / "authority", "EXACT_SCOPE_AUTHORITY_PATH")''',
                '''    authority_mount(root, Path(grant["authority_root"]), args.authority, args.pre)''')
    text = swap(text, '    launch = modes.add_parser("run")\n    for mode in (check, launch):', '''    launch = modes.add_parser("run")
    mount = modes.add_parser("verify-authority-mount")
    mount.add_argument("--probe-request", required=True)
    mount.add_argument("--authority-sha", required=True)
    mount.add_argument("--pre-sha", required=True)
    for mode in (check, launch, mount):''')
    text = swap(text, '        _, _, plan, count = source_check(args.manifest_sha)', '''        if args.command == "verify-authority-mount":
            need(REQUEST.fullmatch(args.probe_request) and args.probe_request != "3be0c77fe59a44adb42fc85136657f6e"
                 and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)"), "EXACT_NEW_ZERO_GRES_ALIAS_PROBE")
            output = R / "results" / ("training-gemma-vizwiz-native-three-" + args.probe_request)
            authority = AUTHORITY_ALIAS / "authority.json"
            pre = AUTHORITY_ALIAS / "pre.json"
            authority_mount(output, logical_authority(output), authority, pre)
            pinned(authority, 16384, args.authority_sha)
            pinned(pre, 32768, args.pre_sha)
        _, _, plan, count = source_check(args.manifest_sha)''')
    text = swap(text, '        print(json.dumps(dict(passed=True, input_binding_SHA256=INPUT_SHA,',
                '''        if args.command == "verify-authority-mount":
            print(json.dumps(dict(passed=True, probe_request=args.probe_request,
                                  authority_alias=str(AUTHORITY_ALIAS), disjoint_authority_readonly=True,
                                  output_writable=True, source_manifest_SHA256=args.manifest_sha,
                                  input_binding_SHA256=INPUT_SHA, verified_overlays=count,
                                  actual_model_loads=0, actual_optimizer_updates=0, GPU_GO=False), sort_keys=True))
            return
        print(json.dumps(dict(passed=True, input_binding_SHA256=INPUT_SHA,''')
    return text.encode()


def keeper(source, active_compute):
    text = source.decode()
    text = swap(text, f'COMPUTE_SHA = "{WORKER_MF}"',
                f'ORIGINAL_COMPUTE_SHA = "{WORKER_MF}"\nCOMPUTE_SHA = "{active_compute}"\nPACKAGE = HERE / "compute"\n'
                f'OLD_SCOPE = "{OLD_SCOPE}"\nAUTHORITY_ALIAS = Path("{AUTHORITY_GUEST}")')
    text = swap(text, '    need(UUID.fullmatch(request), "EXACT_VIZWIZ_REQUEST_UUID")',
                '    need(UUID.fullmatch(request) and request != OLD_SCOPE, "EXACT_FRESH_V2_VIZWIZ_REQUEST_UUID")')
    text = swap(text, 'def label(request):\n    return "gemma-vizwiz-native-three-" + request[:12]',
                '''def authority_root(request):
    root = scope(request)
    return root.with_name(root.name + "-authority")


def label(request):
    return "gemma-vizwiz-native-three-auth-v2-" + request[:12]''')
    text = swap(text, 'source_manifest_SHA256=COMPUTE_SHA,\n                    verified_overlays=5',
                'source_manifest_SHA256=ORIGINAL_COMPUTE_SHA,\n                    verified_overlays=5')
    text = swap(text, '    package = STAGE / "package"\n    manifest = document(package / "SOURCE_FILES.json", signature=COMPUTE_SHA)',
                '''    original_package = STAGE / "package"
    original = document(original_package / "SOURCE_FILES.json", signature=ORIGINAL_COMPUTE_SHA)
    for name, pin in original.items():
        read(original_package / name, pin["bytes"], pin["SHA256"])
    package = PACKAGE
    manifest = document(package / "SOURCE_FILES.json", signature=COMPUTE_SHA)
    need({n: p for n, p in manifest.items() if n != "worker.py"} ==
         {n: p for n, p in original.items() if n != "worker.py"}, "EXACT_UNCHANGED_NATIVE_COMPANIONS")''')
    text = swap(text, '(STAGE / "package", "/check", "ro")', '(PACKAGE, "/check", "ro")')
    text = swap(text, '(root, str(root), "rw"), (root / "authority", str(root / "authority"), "ro")',
                '(root, str(root), "rw"), (authority_root(request), str(AUTHORITY_ALIAS), "ro")')
    text = swap(text, 'str(root / "authority/authority.json")', 'str(AUTHORITY_ALIAS / "authority.json")')
    text = swap(text, 'str(root / "authority/pre.json")', 'str(AUTHORITY_ALIAS / "pre.json")')
    for name in ("dispatch.json", "holder-release.json", "pre.json", "post.json"):
        text = swap(text, f'root / "authority/{name}"', f'authority_root(args.request) / "{name}"')
    text = swap(text, '    authority = root / "authority"\n', '    authority = authority_root(args.request)\n', 3)
    text = swap(text, '    request = grant_gate(grant, args.release_sha, args.manifest_sha, time.time())\n    root = scope(request)\n    authority = authority_root(args.request)',
                '    request = grant_gate(grant, args.release_sha, args.manifest_sha, time.time())\n    root = scope(request)\n    authority = authority_root(request)')
    text = swap(text, 'str(STAGE / "package/reduce.py")', 'str(PACKAGE / "reduce.py")')
    text = swap(text, '                          pre_SHA256=sha256(pre_raw).hexdigest(), holder_release_SHA256=args.release_sha,',
                '                          authority_root=str(authority), pre_SHA256=sha256(pre_raw).hexdigest(),\n'
                '                          holder_release_SHA256=args.release_sha,')
    text = swap(text, '    root.mkdir(mode=0o700)\n        authority.mkdir(mode=0o700)',
                '    need(not os.path.lexists(root) and not os.path.lexists(authority), "EXACT_NEW_SPLIT_SCOPE")\n'
                '        root.mkdir(mode=0o700)\n        authority.mkdir(mode=0o700)')
    text = swap(text, '         and run["root_GO"] is True and pre["step"] != step',
                '         and run["root_GO"] is True and run["authority_root"] == str(authority) and pre["step"] != step')
    text = swap(text, '    need(set(members) == expected, "EXACT_KEEPER_SOURCE_CLOSURE")',
                '''    expected.update("compute/" + name for name in ("SOURCE_FILES.json", "worker.py", "reduce.py",
                    "private_cache.py", "snapshot.py", "MODEL_BINDING.json", "continuous-plan.json"))
    need(set(members) == expected, "EXACT_KEEPER_SOURCE_CLOSURE")''')
    text = swap(text, 'def grant_gate(value, release_pin, manifest_sha, now):', '''def alias_proof(value, request):
    proof, row = value["worker"], value["row"]
    probe = proof["probe_request"]
    need(UUID.fullmatch(probe) and probe not in (request, OLD_SCOPE) and
         proof == dict(passed=True, probe_request=probe, authority_alias=str(AUTHORITY_ALIAS),
                       disjoint_authority_readonly=True, output_writable=True, source_manifest_SHA256=COMPUTE_SHA,
                       input_binding_SHA256=INPUT_SHA, verified_overlays=5, actual_model_loads=0,
                       actual_optimizer_updates=0, GPU_GO=False) and
         type(row) is list and len(row) == 9 and NUMBERED.fullmatch(row[0]) and
         row[1:4] == ["gemma-vizwiz-authority-alias-probe-" + probe[:12], "COMPLETED", "0:0"] and row[5] == NODE and
         tres(row[6]) in ({"cpu": "2", "mem": "4G", "node": "1"}, {"cpu": "2", "mem": "4096M", "node": "1"},
                         {"cpu": "4", "mem": "8G", "node": "1"}, {"cpu": "4", "mem": "8192M", "node": "1"}),
         "EXACT_INDEPENDENT_ZERO_GRES_AUTHORITY_ALIAS_PROOF")
    end(row, lambda item: item[2:4] == ["COMPLETED", "0:0"], time.time())
    return row


def grant_gate(value, release_pin, manifest_sha, now):''')
    text = swap(text, '    controller = configure_controller(base, request)\n    # Static',
                '''    alias_pin = grant["authority_alias_proof_SHA256"]
    qualified = alias_proof(document(args.alias_proof, signature=alias_pin, private=True), request)
    controller = configure_controller(base, request)
    # Static''')
    text = swap(text, '        census(clock, base, request, holder)',
                '''        census(clock, base, request, holder)
        need(accounting(clock, [qualified[0]]) == [qualified], "EXACT_CURRENT_ALIAS_PROBE_ACCOUNTING")''')
    text = swap(text, 'holder_release_SHA256=args.release_sha, keeper_manifest_SHA256=args.manifest_sha,',
                'holder_release_SHA256=args.release_sha, keeper_manifest_SHA256=args.manifest_sha,\n'
                '                        authority_alias_proof_SHA256=alias_pin, authority_alias_probe_row=qualified,')
    text = swap(text, '    wanted = [PREFLIGHT_ROW, holder, *phases.values()]',
                '    wanted = [PREFLIGHT_ROW, dispatch["authority_alias_probe_row"], holder, *phases.values()]')
    text = swap(text, '        if name == "run":\n            for name in ("grant", "release"):',
                '        if name == "run":\n            child.add_argument("--alias-proof", required=True, type=Path)\n'
                '            for name in ("grant", "release"):')
    return text.encode()


def render():
    compute = original(WORKER_DIR, WORKER_MF)
    old = original(KEEPER_DIR, KEEPER_MF)
    compute["worker.py"] = worker(compute["worker.py"])
    compute["SOURCE_FILES.json"] = wire({name: tag(raw) for name, raw in compute.items()})
    active = tag(compute["SOURCE_FILES.json"])["SHA256"]
    old["keeper.py"] = keeper(old["keeper.py"], active)
    old.update({"compute/" + name: value for name, value in compute.items()})
    for name, data in old.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    final = wire({name: tag(data) for name, data in old.items()})
    old["SOURCE_FILES.json"] = final
    return old, active, tag(final)["SHA256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files, compute, final = render()
    args.out.mkdir(mode=0o700)
    for name, data in files.items():
        path = args.out / name
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    print(json.dumps(dict(scope_replay_excluded=OLD_SCOPE, original_trace_SHA256=TRACE,
                          original_independent_terminal_SHA256=ORIGINAL_TERMINAL, compute_SHA256=compute,
                          rendered_manifest_SHA256=final, files=len(files)-1, GPU_GO=False), sort_keys=True))


if __name__ == "__main__":
    main()
