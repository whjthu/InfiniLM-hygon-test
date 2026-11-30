"""Render the CP22 owner from the exact approved .6309 production bytes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
BASE_MF = "6ad84872c34c52fb987465678c5c903dd825e530e66572912e3af67e6227d4ac"
GUEST_MF = "f80c9cfadf715dd8f15cf41f7a9bb1df54e7802439ed359b1273acfbc2090b2e"
CPU_SHA = "538a0665dd9a6adcd654e3f385f748009769bc784246740984efad392649d77c"
CPU_MEMBER = "original-6311-stdout.json"
OLD_SCOPE = "5fa3146bb23d492db044073fafedc0a2"
OLD_LABEL = "training-hunyuanvideo-t09-cp21-pair-5fa3146bb23d"
CP21_PINS = {"native_rate": "36d67f31063e65d2e2ee3266cb11b2493a456da0fef41f7f11d35be3a7b579cf",
             "half_rate": "fad6ba43f73502a633b8d92d2c3d96f088f264766ee795467a795822dc889d6e"}
APPROVED = "SOLE_ROOT_AFTER_FRESH_N13_CP22_PAIR_PLACEMENT"
FLAGS = ("GPU_GO", "root_GO", "training_GO")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def wire(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def pin(raw):
    return dict(bytes=len(raw), SHA256=sha256(raw).hexdigest())


def swap(text, old, new):
    need(text.count(old) == 1, "EXACT_APPROVED_6309_SOURCE_ANCHOR: " + old[:80])
    return text.replace(old, new, 1)


def members(root, digest):
    raw = (root / "SOURCE_FILES.json").read_bytes()
    need(pin(raw)["SHA256"] == digest, "EXACT_FROZEN_CP22_INPUT_MANIFEST")
    document = json.loads(raw)
    expected = document["files"]
    files = {}
    for name, signature in expected.items():
        need(name == Path(name).name and name not in (".", ".."), "EXACT_FLAT_SOURCE_MEMBER")
        body = (root / name).read_bytes()
        need(pin(body) == signature, "EXACT_FROZEN_CP22_MEMBER_BYTES")
        files[name] = body
    return files, document


def scope(request):
    need(re.fullmatch("[0-9a-f]{32}", request) and request[:12] not in {OLD_SCOPE[:12], "01dfca6e9b70"},
         "EXACT_NEW_CP22_BUSINESS_SCOPE")
    return "training-hunyuanvideo-t09-cp22-pair-" + request[:12]


def claim_for(raw, request, approved=None):
    claim = json.loads(raw)
    claim.pop("cp21_paired_diagnostic_GO_requires_fresh_root_authority")
    for field in ("previous_disabled_claim_SHA256", "previous_disabled_manifest_SHA256"):
        claim.pop(field)
    claim["native_initialization_CP20_SHA256"] = claim.pop("paired_checkpoint_source")
    claim.update(request_id=request, label=scope(request), checkpoint_steps=[22], prior_GPU_step="1103606.6309",
                 prior_CP21_CPU_step="1103606.6311", original_CP21_CPU_stdout_SHA256=CPU_SHA,
                 prior_approved_owner_manifest_SHA256=BASE_MF, cp22_guest_manifest_SHA256=GUEST_MF,
                 paired_checkpoint_source=CP21_PINS,
                 cp22_paired_diagnostic_GO_requires_fresh_root_authority=True,
                 recipe_scope="One native factor-1 Muon step22 from each verified CP21, one model load",
                 independent_read_scope="Independent physical post and masked readback of two CP22 files",
                 state="DISABLED_PENDING_NEW_N13_ROOT_PLACEMENT", **{key: False for key in FLAGS})
    if approved is None:
        return wire(claim)
    candidate = json.loads(approved)
    need(candidate == dict(claim, state=APPROVED, **{key: True for key in FLAGS}),
         "EXACT_FRESH_SEPARATELY_ADOPTED_CP22_OWNER_CLAIM")
    return approved


def production_for(raw):
    text = raw.decode()
    text = swap(text, "derived_step21_body.py", "derived_step22_body.py")
    text = swap(text, "    retired=False\n    def capture(module,args,output):\n        nonlocal retired",
                "    arms=[]\n    def capture(module,args,output):")
    text = swap(text, """        if retired or type(step) is not int or step<1:
            return
        retired=True
        handle.remove()
        if step!=21:
            return""", """        if type(step) is not int or step<1:
            return
        from promotion import ARM_PINS
        arm=frame.f_locals["trace"]["arm"]
        need(step==22 and len(arms)<2 and arm==tuple(ARM_PINS)[len(arms)], "EXACT_STEP22_FORWARD_ARM_SEQUENCE")
        arms.append(arm)
        path=RUN/("production-first-forward.json" if len(arms)==1 else "production-second-forward.json")
        if len(arms)==2:
            handle.remove()""")
    text = swap(text, "save(RUN/'production-first-forward.json',dict(ctx,global_step=step,process_PID=os.getpid(),",
                "save(path,dict(ctx,global_step=step,arm=arm,process_PID=os.getpid(),")
    text = swap(text, "first_only_hook_removed=True,trace_or_profiler=False",
                "first_only_hook_removed=len(arms)==2,trace_or_profiler=False")
    text = swap(text, "        from paired_bootstrap import run as run_pair\n        run_pair(cli_argv,ctx)",
                '        from guest import run as run_pair\n        run_pair(cli_argv,ctx,RUN/"src"/' + repr(CPU_MEMBER) + ')')
    text = swap(text, "'miopen-ingress','first-forward','private-state','first-error'",
                "'miopen-ingress','first-forward','second-forward','private-state','first-error'")
    text = swap(text, "        host,mount,miopen,forward,private=(data[key] for key in\n"
                "                ('host-private-bind','mount-ingress','miopen-ingress','first-forward','private-state'))",
                "        host,mount,miopen,first,second,private=(data[key] for key in\n"
                "                ('host-private-bind','mount-ingress','miopen-ingress','first-forward','second-forward','private-state'))")
    text = swap(text, """             and forward['process_PID']==miopen['process_pid'] and forward['global_step']==21
             and forward['native_forward_returned'] and forward['first_only_hook_removed'] and not forward['extra_device_sync']
             and forward['backend_SHA256']==BACKEND_SHA and forward['model_source_SHA256']==MODEL_CODE_SHA""",
                """             and [first['arm'],second['arm']]==['native_rate','half_rate']
             and first['first_only_hook_removed'] is False and second['first_only_hook_removed'] is True
             and all(f['process_PID']==miopen['process_pid'] and f['global_step']==22
                     and f['native_forward_returned'] is True and f['extra_device_sync'] is False
                     and f['backend_SHA256']==BACKEND_SHA and f['model_source_SHA256']==MODEL_CODE_SHA
                     for f in (first,second))""")
    text = swap(text, "        verify_mapping(miopen['maps_before'],forward['first_forward_map'],miopen['bound_map_identity'])",
                "        for forward in (first,second):\n"
                "            verify_mapping(miopen['maps_before'],forward['first_forward_map'],miopen['bound_map_identity'])")
    return text.encode()


def render(request, base, guest, original_cpu, approved=None):
    label = scope(request)
    files, original = members(base, BASE_MF)
    incoming, closure = members(guest, GUEST_MF)
    need(set(incoming) == {"guest.py", "pair.py", "promotion.py", "read_cp22.py"} and closure["GPU_GO"] is False
         and files["pair.py"] == incoming["pair.py"], "EXACT_CP22_GUEST_CLOSURE_AND_SHARED_6309_HELPER")
    stdout = original_cpu.read_bytes()
    need(pin(stdout) == dict(bytes=1126, SHA256=CPU_SHA), "EXACT_6311_ORIGINAL_CPU_STDOUT")
    receipt = json.loads(stdout)
    need(receipt["request"] == OLD_SCOPE and receipt["actual_zero_GRES_step"] == "1103606.6311"
         and receipt["original_GPU_step"] == "1103606.6309" and receipt["passed"] is True,
         "EXACT_6311_ORIGINAL_CP21_CPU_READ")
    files["CLAIM.json"] = claim_for(files["CLAIM.json"], request, approved)
    for name in ("pair_derive.py", "paired_bootstrap.py", "read_cp21.py"):
        files.pop(name)
    files.update(incoming)
    files[CPU_MEMBER] = stdout
    files["paired_review.py"] = (HERE / "paired_review.py").read_bytes()
    text = files["contract.py"].decode()
    text = swap(text, repr(OLD_LABEL), repr(label))
    text = swap(text, repr(OLD_SCOPE), repr(request))
    files["contract.py"] = text.encode()
    placement = files["placement.py"].decode()
    placement = swap(placement, "authority['cp21_paired_diagnostic_GO'] is True",
                     "authority['cp22_paired_diagnostic_GO'] is True\n"
                     "         and authority['original_CP21_CPU_stdout_SHA256']==" + repr(CPU_SHA)
                     + "\n         and authority['cp22_guest_manifest_SHA256']==" + repr(GUEST_MF))
    files["placement.py"] = placement.encode()
    files["production_scope.py"] = production_for(files["production_scope.py"])
    terminal = files["read_terminal.py"].decode()
    terminal = swap(terminal, '"INDEPENDENT_T09_CP21_PAIR_TERMINAL"', '"INDEPENDENT_T09_CP22_PAIR_TERMINAL"')
    terminal = swap(terminal, '    need(len(json.dumps(result).encode()) <= 16384,',
                    '''    result.update(request=REQUEST, independent_post_clear=result.get("independent_release") is True,
                  actual_updates=result["completed_updates"], gpu=result.get("numbered_accounting",{}).get("gpu"),
                  post_accounting=result.get("numbered_accounting",{}).get("post"),
                  summary_SHA256=result["native"].get("summary_pin",{}).get("SHA256"))
    if result["passed"]:
        result["physical_post_evidence"] = result["post"]
        result["post"] = result["post_accounting"]
    need(len(json.dumps(result).encode()) <= 16384,''')
    files["read_terminal.py"] = terminal.encode()
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    original["files"] = {name: pin(raw) for name, raw in files.items()}
    original.update(ancestor_6309_manifest_SHA256=BASE_MF, cp22_guest_manifest_SHA256=GUEST_MF,
                    original_CP21_CPU_stdout_SHA256=CPU_SHA)
    return {**files, "SOURCE_FILES.json": wire(original)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    for arg in ("base", "guest", "original-cpu", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--claim", type=Path)
    args = parser.parse_args()
    files = render(args.request, args.base, args.guest, args.original_cpu,
                   args.claim.read_bytes() if args.claim else None)
    args.out.mkdir(mode=0o700)
    for name, raw in files.items():
        with (args.out / name).open("xb") as stream:
            stream.write(raw)
    print(json.dumps(dict(request=args.request, members=len(files)-1,
                          manifest_SHA256=pin(files["SOURCE_FILES.json"])["SHA256"], GPU_GO=args.claim is not None)))


if __name__ == "__main__":
    main()
