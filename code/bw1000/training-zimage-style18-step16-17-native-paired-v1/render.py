"""Render one same-code continuous and CP10 diagnostic training loop."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BASE = HERE.parent / "t07-style18-resume10-b90028e67ec3-v2"
BASE_MANIFEST = "b42c4f00b97f8970d508d818bd467d4743796a18500217d2b941ce0811e7cf6f"
ARCHIVE = "f96d58b54085a3c33c5a57a033a3228f9770cc541a25eb8bc35d91d1e6da1fa6"
ORIGINAL_LOOP = "2f28a3c44bce08906f25dd4862201b4f615aaa9459f9d560744046812eb5610f"


def pin(raw):
    return dict(bytes=len(raw), SHA256=sha256(raw).hexdigest())


def need(value, reason):
    if not value:
        raise ValueError(reason)


def read(path, digest):
    raw = path.read_bytes()
    need(pin(raw)["SHA256"] == digest, "EXACT_ORIGINAL_STYLE18_SOURCE_OR_BOUNDARY")
    return raw


def wire(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def swap(text, old, new):
    need(text.count(old) == 1, "EXACT_V2_NATIVE_LOOP_ANCHOR: " + old[:80])
    return text.replace(old, new, 1)


def render():
    original = json.loads(read(REPO / "results/bw1000/2026-11-30/zimage-style18-step16-17-original-boundary.json", ARCHIVE))
    need(original["first_recorded_loss_and_preclip_drift"] == 17 and original["state_at_after_16_before_17"] is None
         and original["shared_CP10"]["bytes"] == 60423969 and original["recipe"]["train_rows"] == 12
         and original["recipe"]["nominal_steps"] == 25, "EXACT_KNOWN_HISTORICAL_GAP")
    base = json.loads(read(BASE / "SOURCE_FILES.json", BASE_MANIFEST))["files"]
    def verified(name):
        body = read(BASE / name, base[name]["SHA256"])
        need(pin(body) == base[name], "EXACT_V2_MEMBER_EXTENT")
        return body
    loop = verified("training_loop.py").decode()
    old = read(HERE.parent / "training-zimage-style18-native25-resume20-v3/training_loop.py", ORIGINAL_LOOP).decode()
    claim = json.loads(read(HERE.parent / "training-zimage-style18-native25-resume20-v3/CLAIM.json",
                            original["admitted_original_sources"]["original_claim"]["SHA256"]))
    need('if mode=="continuous":\n        return range(1,26)' in old and claim["checkpoint_steps"] == [10,20,25],
         "EXACT_1139_NATIVE_CONTINUOUS_SCHEDULE_AND_TRIGGER")
    loop = swap(loop, "prepare_checkpoint, confirm_checkpoint",
                "prepare_checkpoint, confirm_checkpoint, original_contract")
    loop = swap(loop, "def run(model, torch, output, mode, claim, deadline):",
                (HERE / "boundary.inc.py").read_text(encoding="utf-8").strip() + "\n\n\n"
                "def run(model, torch, output, mode, claim, deadline):")
    loop = swap(loop, '    if mode=="resume10":\n        return range(11,26)',
                '    if mode=="continuous":\n        return range(1,26)\n    if mode=="resume10":\n        return range(11,26)')
    loop = swap(loop, '    write(output/"contract.json",recipe)', '    original_contract(PACKAGE,recipe)\n'
                '    need(claim["checkpoint_steps"]==[10,20,25],"EXACT_NATIVE_10_20_25_CHECKPOINT_TRIGGER")\n'
                '    write(output/"contract.json",recipe)\n'
                '    boundary = output / "step16-17-private"\n    boundary.mkdir(mode=0o700)')
    loop = swap(loop, "            ordinal=(step-1)%12",
                '            if step == 17:\n'
                '                observe_boundary(boundary,"before17",model,optimizer,progress,scheduler,\n'
                '                                 scheduler_contract,recipe,common,resume,named,deadline)\n'
                '            ordinal=(step-1)%12')
    loop = swap(loop, '            append(journal,dict(global_step=step,event="optimizer_intent"))',
                '''            if step == 17:
                observe_step17(boundary,optimizer,named,operands,val,norm_value,common)
            append(journal,dict(global_step=step,event="optimizer_intent"))''')
    loop = swap(loop, '            completed.append(step)',
                '''            if step == 16:
                observe_boundary(boundary,"after16",model,optimizer,progress,scheduler,
                                 scheduler_contract,recipe,common,resume,named,deadline)
            completed.append(step)''')
    loop = swap(loop, '[r["global_step"] for r in receipts]==[20,25]',
                '[r["global_step"] for r in receipts]==([10,20,25] if mode=="continuous" else [20,25])')
    worker = verified("worker.py").decode()
    worker = swap(worker, '    need(sys.argv[1:]==["resume10"], "One isolated resume10 process required")\n    mode="resume10"',
                  '    need(len(sys.argv)==2 and sys.argv[1] in ("continuous","resume10"), "EXACT_FRESH_PAIR_ARM")\n'
                  '    mode=sys.argv[1]')
    worker = swap(worker, '    gate=current_worker()', '''    gate=current_worker()
    need(gate["pair_arm"]==mode and gate["request"]!=REQUEST and gate["request"]!="1d26c9a5ed994b06b6762359c2902606",
         "EXACT_NEW_PROFILE_SCOPE_AND_ARM")
    request=gate["request"]''')
    worker = swap(worker, '    result = dict(request=REQUEST, step=step, passed=False, planned_optimizer_updates=15,',
                  '    result = dict(request=request, arm=mode, step=step, passed=False,\n'
                  '                  planned_optimizer_updates=25 if mode=="continuous" else 15,')
    files = {"training_loop.py": loop.encode(), "worker.py": worker.encode(),
             "resume10_policy.py": verified("resume10_policy.py"),
             "private_state.py": verified("private_state.py"),
             "compare.py": (HERE / "compare.py").read_bytes()}
    for name, raw in files.items():
        compile(raw, name, "exec")
    return {**files, "SOURCE_FILES.json": wire(dict(files={name: pin(raw) for name, raw in files.items()},
                            historical_boundary_SHA256=ARCHIVE, original_v2_manifest_SHA256=BASE_MANIFEST,
                            planned_optimizer_updates={"continuous": 25, "resume10": 15}, GPU_GO=False))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = render()
    args.out.mkdir(mode=0o700)
    for name, raw in files.items():
        with (args.out / name).open("xb") as stream:
            stream.write(raw)
    print(json.dumps(pin(files["SOURCE_FILES.json"]), sort_keys=True))
