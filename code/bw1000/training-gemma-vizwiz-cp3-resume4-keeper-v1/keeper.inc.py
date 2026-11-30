CP3 = RESULTS / "training-gemma-vizwiz-native-three-9ce4db7d49844b228f511f863a9c8f5b/native/train/checkpoint-3"
CP4_INPUT_ALIAS = "/vizwiz-resume4-inputs.json"
CP4_OVERLAYS = ("gemma_vizwiz_resume4.py", "vizwiz_cp4_observer.py",
                "vizwiz_cp4_resume_runtime.py", "vizwiz_cp4_inputs.py")


def cp4_binding(path, pin, expected_request=None):
    need(HEX.fullmatch(pin) and path.name == "binding.json" and path.parent.parent == RESULTS
         and path.parent.name.startswith("vizwiz-cp3-resume4-inputs-"), "EXACT_REAL_TARGET_CP4_BINDING_PATH")
    value = document(path, 128 << 10, pin, private=True)
    request = value["request"]
    need(UUID.fullmatch(request) and (expected_request is None or request == expected_request)
         and path.parent.name == "vizwiz-cp3-resume4-inputs-" + request
         and value["schema"] == "vizwiz-native-cp3-resume4-inputs-v1" and value["checkpoint"] == str(CP3)
         and value["original_request"] == "9ce4db7d49844b228f511f863a9c8f5b"
         and value["original_CP3_reader_stdout_SHA256"] == "d82dcbaf61682af1ffcf5198b83ce2f4b7da4e77a840d061bbfaebf15d561208"
         and value["arrow_SHA256"] == "6b8e52c0a2626c1cefe53d8eadb6ce08c27563d67dcba92f246e6c481a00d967"
         and value["training_READY"] is False and len(value["files"]) == 17,
         "EXACT_NEW_BUSINESS_REQUEST_FROM_EXISTING_INPUT_FREEZER")
    return value


def cp3_history(clock):
    handles = ["1103606.6289", "1103606.6290", "1103606.6291"]
    actual = {row[0]: row for row in accounting(clock, handles)}
    need(set(actual) == set(handles), "EXACT_PRIOR_NATIVE_CP3_CHAIN_ACCOUNTING")
    gpu, post, reader = (actual[step] for step in handles)
    need(gpu == [handles[0], "gemma-vizwiz-native-three-persistent-cp3-v5-9ce4db7d4984-gpu",
                  "COMPLETED", "0:0", "95", NODE, "cpu=64,gres/dcu=8,mem=224000M,node=1",
                  "2026-11-30T18:35:51", "2026-11-30T18:37:26"]
         and post == [handles[1], "gemma-vizwiz-native-three-persistent-cp3-v5-9ce4db7d4984-post",
                      "COMPLETED", "0:0", "0", NODE, "cpu=2,mem=4G,node=1",
                      "2026-11-30T18:37:29", "2026-11-30T18:37:29"]
         and reader[:7] == [handles[2], "vizwiz-cp3-read-b62ee309cd47", "COMPLETED", "0:0", "13", NODE, "cpu=2,mem=8G,node=1"]
         and post[8] <= reader[7] <= reader[8], "EXACT_PRIOR_CP3_NATIVE_AND_INDEPENDENT_CPU_CLOSURE")


def prepare_preview(args):
    """Create only the private disabled fixture and return the zero-GRES argv."""
    binding = cp4_binding(args.binding, args.binding_sha)
    need(args.request != binding["request"] and os.geteuid() == UID and "SLURM_STEP_ID" not in os.environ,
         "EXACT_INDEPENDENT_CP4_PREVIEW_REQUEST")
    root, authority = scope(args.request), authority_root(args.request)
    need(not os.path.lexists(root) and not os.path.lexists(authority), "EXCLUSIVE_NEW_CP4_PREVIEW_ROOT")
    root.mkdir(mode=0o700)
    authority.mkdir(mode=0o700)
    proof = write(authority / "authority.json", dict(request=args.request, GPU_GO=False, kind="zero_gres_cp4_fixture"))
    pre = write(authority / "pre.json", dict(request=args.request, GPU_GO=False, kind="zero_gres_cp4_pre_fixture"))
    argv = overlay_argv(args.request, proof, pre, args.binding, args.binding_sha)
    return dict(request=args.request, binding_request=binding["request"], parent=PARENT, node=NODE,
                label="vizwiz-cp4-overlay-preflight-" + args.request[:12], exec_argv=argv, GPU_GO=False,
                stdout=str(root / "overlay-preflight.stdout"), reducer_requires_independent_terminal=True)
