"""Render a new T09 paired owner from the exact original .3640 and paired sources."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
OWNER=HERE.parent/"training-hunyuanvideo-t09-sft-repeat2-ro393-miopen-untraced-v3"
PAIR=HERE.parent/"training-hunyuanvideo-t09-cp20-step21-paired-lr-v1"
OWNER_MF="77be1e9870853872bc4930f0d60f80c292f57e0c223d7f91fc92af206e03d971"
PAIR_MF="d566e8214203ec6678155fdde0e4da735303a75e21354d2d7d9d64a0506a27e4"
BASE_REQUEST="f911ca35708844559588ee70ecd88912"
CP20_SHA="53f89e26678ff2853d2c8d7482ba63d80c6ec2c1a28e8f0881856e2c29ce3331"
REHASH_SHA="c815dac76edf176b6f80a780b8309e3e2dac568b579eec2002e7825e2de68616"
REHASH_REQUEST="374cf6bcd9454532b8cfcd8165ab3c80"


def need(ok,code):
    if not ok:
        raise ValueError(code)


def pin(raw):
    return dict(bytes=len(raw),SHA256=sha256(raw).hexdigest())


def exact(path,expected):
    raw=path.read_bytes()
    need(pin(raw)["SHA256"]==expected,"EXACT_FROZEN_T09_SOURCE: "+path.name)
    return raw


def members(folder,digest):
    manifest=json.loads(exact(folder/"SOURCE_FILES.json",digest))["files"]
    files={name:exact(folder/name,stamp["SHA256"]) for name,stamp in manifest.items()}
    need(all(pin(raw)==manifest[name] for name,raw in files.items()),"EXACT_FROZEN_T09_MEMBER_EXTENT")
    return files


def swap(text,old,new):
    need(text.count(old)==1,"EXACT_ORIGINAL_T09_OWNER_ANCHOR: "+old[:75])
    return text.replace(old,new,1)


def wire(data):
    return (json.dumps(data,sort_keys=True,allow_nan=False)+"\n").encode()


def render(request, receipt, adopted_claim=None):
    need(re.fullmatch("[a-f0-9]{32}",request) is not None and request not in
         (BASE_REQUEST,"80e60c5dab1cd4eda2b3d99be39c96d4",REHASH_REQUEST),
         "EXACT_NEW_PAIRED_T09_REQUEST")
    actual=json.loads(exact(receipt,REHASH_SHA))["response"]
    need(actual["request"]==REHASH_REQUEST and actual["HunyuanVideo"]==
         {"CP20_match":True,"step_history_match":True} and actual["actual_GPU_submissions"]==0,
         "EXACT_ACTUAL_ORIGINAL_794_ASSET_REHASH")
    files=members(OWNER,OWNER_MF)
    science=members(PAIR,PAIR_MF)
    old=json.loads(files["CLAIM.json"])
    label="training-hunyuanvideo-t09-cp21-pair-"+request[:12]
    claim=dict(old,request_id=request,label=label,planned_optimizer_updates=2,checkpoint_steps=[21],
               state="DISABLED_PENDING_NEW_N13_ROOT_PLACEMENT",GPU_GO=False,root_GO=False,training_GO=False,
               diagnostic_only=True,planned_resume_arms=["native_rate","half_rate"],nominal_native_steps=25,
               planned_new_process_resume_updates=0,paired_checkpoint_source=CP20_SHA,
               private_readonly_rehash_SHA256=REHASH_SHA,production_performance_scope=False)
    claim["recipe_scope"]="One restored native Muon step21 at each of the two rates (one model load)"
    claim["independent_read_scope"]="One retained actual attempt and independent CPU readback of two CP21 files"
    claim["cp21_paired_diagnostic_GO_requires_fresh_root_authority"]=claim.pop("untraced_native_sft25_GO_requires_fresh_root_authority")
    del claim["same_native_window_repetition"]
    if adopted_claim is not None:
        chosen=json.loads(adopted_claim)
        want=dict(claim,GPU_GO=True,root_GO=True,training_GO=True,state="SOLE_ROOT_AFTER_FRESH_N13_CP21_PAIR_PLACEMENT")
        need(chosen==want,"EXACT_EXPLICIT_PAIR_ROOT_CLAIM_SCHEMA")
    files["CLAIM.json"]=wire(claim) if adopted_claim is None else adopted_claim
    contract=files["contract.py"].decode()
    contract=swap(contract,repr(old["label"]).replace("'",'"'),repr(label))
    contract=swap(contract,f'"{BASE_REQUEST}"',repr(request))
    files["contract.py"]=contract.encode()
    placement=files["placement.py"].decode()
    placement=swap(placement,"authority['untraced_native_sft25_GO'] is True","authority['cp21_paired_diagnostic_GO'] is True")
    files["placement.py"]=placement.encode()

    worker=files["native_worker.py"].decode()
    worker=swap(worker,"from assigned_kfd import assigned_kfd","from assigned_kfd import assigned_kfd\nfrom pair import CP20")
    worker=swap(worker,'"--run-name", LABEL, "--lock-root", str(RUN / "locks"), "--lock-host", node]',
                '"--run-name", LABEL, "--lock-root", str(RUN / "locks"), "--lock-host", node,\n'
                '            "--resume-from-checkpoint", str(CP20)]')
    worker=swap(worker,'"planned_updates": 25,','"planned_updates": 2,')
    files["native_worker.py"]=worker.encode()

    production=files["production_scope.py"].decode()
    production=swap(production,"PLAN=25","PLAN=2")
    production=swap(production,"Path(frame.f_code.co_filename)==BACKEND",
                    "Path(frame.f_code.co_filename)==RUN/'src/derived_step21_body.py'")
    production=swap(production,"if step!=1:","if step!=21:")
    production=swap(production,"and forward['global_step']==1","and forward['global_step']==21")
    production=production.replace("warm_only_hook_removed","first_only_hook_removed")
    production=swap(production,"state=dict(passed=False,planned_updates=25","state=dict(passed=False,planned_updates=2")
    production=swap(production,"        sys.argv=list(cli_argv)\n        sys.path[0]=str(CLI.parent)\n        runpy.run_path(str(CLI),run_name='__main__')",
                     "        from paired_bootstrap import run as run_pair\n        run_pair(cli_argv,ctx)")
    files["production_scope.py"]=production.encode()

    controller=files["controller.py"].decode()
    controller=swap(controller,"from review import COLUMNS, native, post","from review import COLUMNS, post\nfrom paired_review import native")
    controller=controller.replace('"planned_updates": 25','"planned_updates": 2').replace('"missing_updates": 25','"missing_updates": 2')
    controller=swap(controller,'result["missing_updates"] = 25 - result["completed_updates"]',
                    'result["missing_updates"] = 2 - result["completed_updates"]')
    start=controller.index('        try:\n            result["timing"]=measured_native')
    end=controller.index('        try:\n            result["post"]',start)
    controller=controller[:start]+controller[end:]
    start=controller.index('        if not result["production_evidence"]["passed"]')
    end=controller.index('        result["execution_state"]',start)
    controller=controller[:start]+'''        result["passed"] = (result["production_evidence"]["passed"] and result["release_permitted"]
                            and result["native"]["native_evidence_complete"] and gpu_row is not None
                            and result["native"]["actual_GPU_step"]==gpu_row[0]
                            and all(item["passed"] for item in receipts.values()))
'''+controller[end:]
    files["controller.py"]=controller.encode()

    reader=files["read_terminal.py"].decode()
    reader=swap(reader,"from review import native, post","from review import post\nfrom paired_review import native")
    reader=reader.replace("INDEPENDENT_T09_CACHED_NATIVE25_TERMINAL","INDEPENDENT_T09_CP21_PAIR_TERMINAL").replace('"planned_updates": 25','"planned_updates": 2')
    reader=swap(reader,'result["missing_updates"] = 25 - result["completed_updates"]',
                'result["missing_updates"] = 2 - result["completed_updates"]')
    start=reader.index('        result["timing"]=measured_native')
    end=reader.index("    except",start)
    reader=reader[:start]+'''        need(result["native"]==outcome["native"],"EXACT_REOPENED_PAIR_PROGRESS_AND_FILES")
        result["passed"] = (outcome["passed"] is True and result["native"]["native_evidence_complete"]
                            and gpu_row is not None and result["native"]["actual_GPU_step"]==gpu_row[0])
'''+reader[end:]
    files["read_terminal.py"]=reader.encode()

    paired=science["pair.py"].decode()
    paired=swap(paired,"trace = dict(factor=factor, original_rates=original_rates)",
                "trace = dict(factor=factor, original_rates=original_rates, arm=arm, journal=folder)")
    patched=science["derive.py"].decode()
    patched=swap(patched,'            trace["applied_lr"] = _pair.apply_muon(optimizer, trace["factor"], trace["original_rates"])',
          '''            record = dict(global_step=21,arm=trace["arm"])
            _pair.write(trace["journal"]/"optimizer-intent.json",record)
            trace["applied_lr"] = _pair.apply_muon(optimizer, trace["factor"], trace["original_rates"])
            synchronize()
            _pair.write(trace["journal"]/"optimizer-returned.json",record)''')
    files.update({"pair.py":paired.encode(),"pair_derive.py":patched.encode(),
                  **{name:(HERE/name).read_bytes() for name in ("paired_bootstrap.py","paired_review.py","read_cp21.py")}})
    for name,raw in files.items():
        if name.endswith(".py"):
            compile(raw,name,"exec")
    manifest=wire(dict(files={name:pin(raw) for name,raw in files.items()},owner_3640_manifest_SHA256=OWNER_MF,
                       pair_science_manifest_SHA256=PAIR_MF,original_CP20_rehash_SHA256=REHASH_SHA))
    return {**files,"SOURCE_FILES.json":manifest}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--request",required=True)
    cli.add_argument("--receipt",required=True,type=Path)
    cli.add_argument("--claim",type=Path)
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    products=render(args.request,args.receipt,args.claim.read_bytes() if args.claim else None)
    args.out.mkdir(mode=0o700)
    for name,raw in products.items():
        with (args.out/name).open("xb") as out:
            out.write(raw)
    print(json.dumps(dict(manifest=pin(products["SOURCE_FILES.json"]),members=len(products)-1,
                          GPU_GO=bool(args.claim)),sort_keys=True))
