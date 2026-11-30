"""Bind the immutable Style18 science pair to two independent v2-style owners."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
V2 = HERE.parent / "t07-style18-resume10-b90028e67ec3-v2"
V2_MANIFEST = "b42c4f00b97f8970d508d818bd467d4743796a18500217d2b941ce0811e7cf6f"
V2_OWNER = "2c583fca1da03fb942ad74de3b137488c13e4cc0fd81f9c8dd3a811bd46e97cf"
SCIENCE_MANIFEST = "01553d2dcea364fbcc6997f37e76eda9d393f6d5910e8dfd72a76a68b4ceeb18"
SCIENCE_COMMIT = "3056e1896"
HISTORY_SHA = "a94cd1c70a708d36a3cccc7eda292b705a4e9902d19cc7db49283d8da9394cd3"
ARMS = ("continuous","resume10")
BLOCKED = ("b90028e67ec3","72a6c9de1fe9","1d26c9a5ed99")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def wire(value):
    return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def tag(raw):
    return dict(bytes=len(raw),SHA256=sha256(raw).hexdigest())


def read(path, digest):
    raw=path.read_bytes()
    need(tag(raw)["SHA256"]==digest,"EXACT_ORIGINAL_STYLE18_BYTES: "+path.name)
    return raw


def replace(text, old, new):
    need(text.count(old)==1,"EXACT_V2_ANCHOR: "+old[:72])
    return text.replace(old,new,1)


def scope(pair_id, requests, arm):
    need(arm in ARMS and list(requests)==list(ARMS),"EXACT_TWO_ARM_NAMES")
    ids=(pair_id,*requests.values())
    need(all(re.fullmatch("[a-f0-9]{32}",item) is not None and
             not any(item.startswith(old) for old in BLOCKED) for item in ids) and
         len({item[:12] for item in ids})==3,"EXACT_DISTINCT_FRESH_PAIR_AND_OWNER_REQUESTS")
    peer=next(name for name in ARMS if name!=arm)
    request=requests[arm]
    return dict(request=request,pair_id=pair_id,pair_arm=arm,peer_request=requests[peer],
                label="t07-style18-step16-17-"+arm+"-"+request[:12])


def device(source, selected, source_names):
    text=source.decode()
    text=replace(text,"from resume10_policy import (CLAIM, LABEL, OLD, ORIGINAL_FULL_READ, PACKAGE, REQUEST, SOURCE, WORK,\n"
                 "                             compare, exact, mount_only, need, pin, write)",
                 "from resume10_policy import (CLAIM, OLD, ORIGINAL_FULL_READ, PACKAGE, SOURCE, WORK, exact, mount_only, need, pin, write)\n"
                 "from terminal_guard import identity, terminal\n\n"
                 + "\n".join(f"{key.upper()}={value!r}" for key,value in selected.items())+
                 "\n\ndef scope_fields(signature):\n"
                 "    return dict(request=REQUEST,pair_id=PAIR_ID,pair_arm=PAIR_ARM,peer_request=PEER_REQUEST,\n"
                 "                source_manifest_SHA256=signature)")
    text=replace(text,"info['request']==REQUEST and info['original_SOURCE_FILES_SHA256']==SOURCE\n"
                 "         and set(info['files'])=={'training_loop.py','worker.py','resume10_policy.py','device_entry.py','private_state.py'}",
                 "all(info[key]==value for key,value in "+repr(selected)+".items())\n"
                 f"         and info['original_SOURCE_FILES_SHA256']==SOURCE and info['original_v2_manifest_SHA256']=={V2_MANIFEST!r}\n"
                 f"         and info['paired_science_manifest_SHA256']=={SCIENCE_MANIFEST!r}\n"
                 f"         and set(info['files'])==set({tuple(sorted(source_names))!r})")
    text=replace(text,"def proof(body,pin_sha,before,pre_sha,now):", "def proof(body,pin_sha,before,pre_sha,now,source_sha):")
    text=replace(text,"    p=json.loads(before)\n    need(", "    p=json.loads(before)\n"
                 "    identity(a,scope_fields(source_sha))\n    identity(p,scope_fields(source_sha))\n    need(")
    text=replace(text,"              args.pre_sha,time.time())","              args.pre_sha,time.time(),args.source_sha)")
    text=replace(text,"                  exact(stage/'pre.json',16384),args.pre_sha,time.time())",
                 "                  exact(stage/'pre.json',16384),args.pre_sha,time.time(),args.source_sha)")
    text=replace(text,"'/common-framework/generation/src; exec python3 -B -u /resume10-src/worker.py resume10')",
                 "'/common-framework/generation/src; exec python3 -B -u /resume10-src/worker.py ' + PAIR_ARM)")
    text=replace(text,"    manifest(PACKAGE,gate['source_SHA256'])","    manifest(PACKAGE,gate['source_SHA256'])\n"
                 "    identity(gate,scope_fields(gate['source_SHA256']))")
    text=replace(text,"dict(request=REQUEST,actual_step=actual,", "dict(scope_fields(gate['source_SHA256']),actual_step=actual,")
    start,end=text.index("def independent_terminal(args):"),text.index("\ndef main():")
    return (text[:start]+(HERE/"independent.inc.py").read_text(encoding="utf-8")+"\n"+text[end:]).encode()


def owner(source, historical):
    text=source.decode()
    text=replace(text,"import json","import argparse\nimport json")
    text=replace(text,"                          srun_argv, write)", "                          srun_argv, write, exact, scope_fields)\n"
                 "from terminal_guard import identity")
    # Compute from the sealed source to avoid a self-referential file digest.
    text=replace(text,f'SOURCE_SHA = "{V2_MANIFEST}"',"SOURCE_SHA = None")
    text=replace(text,"    value.update(request=REQUEST, phase=phase,", "    value.update(scope_fields(SOURCE_SHA), phase=phase,")
    text=replace(text,"EXACT_PRIOR_3643_FAILED_AND_3644_POST_ACCOUNTING","EXACT_ARCHIVED_STYLE18_PREDECESSOR_ACCOUNTING")
    prev=[line for line in text.splitlines() if line.startswith("PREVIOUS_STEPS = ")][0]
    text=replace(text,prev,prev+" + "+repr(tuple(tuple(row) for row in historical)))
    text=replace(text,"def run():\n    manifest(HERE, SOURCE_SHA)", "def run(source_sha, root_start_sha):\n"
                 "    global SOURCE_SHA\n    SOURCE_SHA=source_sha\n    manifest(HERE,SOURCE_SHA)")
    text=replace(text,'    auth = json.loads((HERE / "root-start.json").read_bytes())',
                 '    auth = json.loads(exact(HERE/"root-start.json",16384,root_start_sha))\n'
                 '    bound=scope_fields(SOURCE_SHA)\n    identity(auth,bound)\n'
                 '    need(auth["root_sole_owner"] is auth["ordinary_exclusion_until_independent_post"] is True,\n'
                 '         "EXACT_ROOT_EXCLUSION_AND_SOLE_OWNER")')
    text=replace(text,'state = {"request": REQUEST, "epoch": clock.epoch, "planned_optimizer_updates": 15, "gpu_srun_spun": False}',
                 'state = dict(bound,epoch=clock.epoch,planned_optimizer_updates=25 if bound["pair_arm"]=="continuous" else 15,'
                 'gpu_srun_spun=False)')
    text=replace(text,"a = dict(request=REQUEST, label=LABEL, parent=PARENT, node=NODE,",
                 "a = dict(bound, label=LABEL, parent=PARENT, node=NODE,")
    text=replace(text,'pre_sha, time.time())','pre_sha, time.time(), SOURCE_SHA)')
    text=replace(text,'{"request": REQUEST, "pre_SHA256": pre_sha, "epoch": clock.epoch,\n'
                 '                                           "authority_SHA256": authority_sha, "maximum_GPU_seconds": MAX_GPU})',
                 'dict(bound,pre_SHA256=pre_sha,epoch=clock.epoch,authority_SHA256=authority_sha,maximum_GPU_seconds=MAX_GPU))')
    text=replace(text,'    run()','    parser=argparse.ArgumentParser(description=__doc__)\n'
                 '    parser.add_argument("--source-sha",required=True)\n'
                 '    parser.add_argument("--root-start-sha",required=True)\n'
                 '    args=parser.parse_args()\n    run(args.source_sha,args.root_start_sha)')
    return text.encode()


def package(science, pair_id, requests):
    original=read(V2/"SOURCE_FILES.json",V2_MANIFEST)
    v2=json.loads(original)["files"]
    science_raw=read(science/"SOURCE_FILES.json",SCIENCE_MANIFEST)
    science_files=json.loads(science_raw)["files"]
    files={name:read(science/name,entry["SHA256"]) for name,entry in science_files.items()}
    need(set(files)=={"training_loop.py","worker.py","resume10_policy.py","private_state.py","compare.py"} and
         all(tag(raw)==science_files[name] for name,raw in files.items()),"EXACT_CURRENT_3056E1896_SCIENCE_BYTES")
    for name in ("resume10_policy.py","private_state.py"):
        need(tag(files[name])==v2[name],"EXACT_REUSED_V2_PRIVATE_POLICY_BYTES")
    archive=read(REPO/"results/bw1000/2026-11-26/training-t07-3650-style18-from-CP10-15-updates-and-numerical-recovery-failure.json",HISTORY_SHA)
    history=json.loads(archive)["actual_original_pre_gpu_post"][1:]
    need([row[0] for row in history]==["1103606.3650","1103606.3651"],"EXACT_PRIOR_ORIGINAL_3650_AND_POST")
    guarded=read(V2/"device_entry.py",v2["device_entry.py"]["SHA256"])
    ownership=owner(read(V2/"owner.py",V2_OWNER),history)
    result={}
    for arm in ARMS:
        selected=scope(pair_id,requests,arm)
        members=dict(files,**{"owner.py":ownership,"terminal_guard.py":(HERE/"terminal_guard.py").read_bytes(),
                             "v2_SOURCE_FILES.json":original,"paired_science_SOURCE_FILES.json":science_raw})
        members["device_entry.py"]=device(guarded,selected,(*members,"device_entry.py"))
        for name,body in members.items():
            if name.endswith(".py"):
                compile(body,name,"exec")
        manifest=wire(dict(selected,files={name:tag(raw) for name,raw in members.items()},
            original_SOURCE_FILES_SHA256=json.loads(original)["original_SOURCE_FILES_SHA256"],
            original_v2_manifest_SHA256=V2_MANIFEST,paired_science_manifest_SHA256=SCIENCE_MANIFEST,
            paired_science_commit_prefix=SCIENCE_COMMIT,planned_optimizer_updates=25 if arm=="continuous" else 15))
        result[arm]=(selected,{**members,"SOURCE_FILES.json":manifest})
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("pair-id","continuous-request","resume10-request"):
        parser.add_argument("--"+key,required=True)
    for key in ("science","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    args=parser.parse_args()
    arms=package(args.science,args.pair_id,dict(continuous=args.continuous_request,resume10=args.resume10_request))
    args.out.mkdir(mode=0o700)
    entries={}
    for arm,(scope,files) in arms.items():
        target=args.out/scope["label"]
        target.mkdir(mode=0o700)
        for name,raw in files.items():
            with (target/name).open("xb") as handle:
                handle.write(raw)
        entries[arm]=dict(scope,manifest=tag(files["SOURCE_FILES.json"]))
    plan=wire(dict(pair_id=args.pair_id,arms=entries,GPU_GO=False))
    with (args.out/"PAIR.json").open("xb") as handle:
        handle.write(plan)
    print(json.dumps(dict(pair_manifest=tag(plan),arms=entries,GPU_GO=False),sort_keys=True))
