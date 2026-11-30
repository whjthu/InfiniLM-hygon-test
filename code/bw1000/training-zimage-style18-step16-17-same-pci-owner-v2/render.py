"""Derive an immutable pretraining PCI guard over the published paired owner."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType


HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V1=HERE.parent/"training-zimage-style18-step16-17-pair-owner-v1"
V1_SHA="092692f4d6c5a480be8b59e687815012cb93d58a49705b618a949f7260fd9521"
HIP=HERE.parent/"training-hunyuanvideo-cached-resume20-target-v1/runtime_pci.py"


def sha(raw):
    return sha256(raw).hexdigest()


def v1_module():
    raw=(V1/"SOURCE_FILES.json").read_bytes()
    if sha(raw)!=V1_SHA:
        raise ValueError("EXACT_FROZEN_PAIRED_OWNER_V1_MANIFEST")
    manifest=json.loads(raw)["files"]
    for name,stamp in manifest.items():
        member=(V1/name).read_bytes()
        if {"bytes":len(member),"SHA256":sha(member)}!=stamp:
            raise ValueError("EXACT_FROZEN_PAIRED_OWNER_V1_MEMBER")
    module=ModuleType("original_style18_owner_renderer")
    module.__file__=str(V1/"render.py")
    exec(compile((V1/"render.py").read_bytes(),module.__file__,"exec"),vars(module))
    return module


def derive(science,pair_id,requests):
    base=v1_module()
    products=base.package(science,pair_id,requests)
    hip=base.read(HIP,"b42fa0870e69aa7ccf572f132939be3f024d58a7304b64d34ab618be502af401")
    guard=(HERE/"affinity.py").read_bytes()
    for arm,(scope,files) in products.items():
        files.update({"affinity.py":guard,"runtime_pci.py":hip})
        dev=files["device_entry.py"].decode()
        for old,new in (
            ("from terminal_guard import identity, terminal","from terminal_guard import identity, terminal\n"
             "from affinity import observe as observe_affinity, validate as validate_affinity\nfrom runtime_pci import runtime_pci"),
            ("    identity(p,scope_fields(source_sha))","    identity(p,scope_fields(source_sha))\n"
             "    validate_affinity(a,p['boot_id_SHA256'],p['PCIs'])"),
            ("    return gate",'''    if PAIR_ARM == "resume10":
        match=observe_affinity(gate,gate['boot_id_SHA256'],gate['PCIs'],runtime_pci)
        write(WORK/'pci-match.json',match)
        need(match['status']=='matched','PRETRAINING_ASSIGNED_PCI_DOES_NOT_MATCH_FIRST_ARM')
        gate['actual_pretraining_PCI']=match['actual_PCI']
    return gate'''),
            ("    write(work/'independent-terminal.json',verdict)",(HERE/"reader.inc.py").read_text(encoding="utf-8")+
             "    write(work/'independent-terminal.json',verdict)"),
        ):
            dev=base.replace(dev,old,new)
        old=next(line for line in dev.splitlines() if "and set(info['files'])==" in line)
        dev=base.replace(dev,old,"         and info['same_pci_protection']=='v2'\n"
                         "         and set(info['files'])==set("+repr(tuple(sorted(set(files)-{"SOURCE_FILES.json"})))+"),")
        files["device_entry.py"]=dev.encode()
        host=files["owner.py"].decode()
        for old,new in (
            ("from terminal_guard import identity","from terminal_guard import identity\n"
             "from affinity import peer_certificate, validate as validate_affinity"),
            ('            pre, pre_sha = snapshot(clock, "pre")',
             '''            certificate=None
            if bound["pair_arm"]=="resume10":
                certificate=peer_certificate(HERE.parent,auth,time.time(),clock.query,exact,live_fields,TERMINAL)
            pre, pre_sha = snapshot(clock, "pre")'''),
            ("a = dict(bound, label=LABEL, parent=PARENT, node=NODE,",
             "a = dict(bound, label=LABEL, parent=PARENT, node=NODE, first_arm_PCI_certificate=certificate,"),
        ):
            host=base.replace(host,old,new)
        files["owner.py"]=host.encode()
        worker=files["worker.py"].decode()
        mark='        result["physical_PCI"] = pci'
        files["worker.py"]=base.replace(worker,mark,
            '        if mode=="resume10":\n            need(pci==gate["actual_pretraining_PCI"],"EXACT_PRETRAINING_AND_NATIVE_PCI")\n'+mark).encode()
        manifest=json.loads(files["SOURCE_FILES.json"])
        manifest.update(same_pci_protection="v2",paired_owner_v1_manifest_SHA256=V1_SHA,
                        files={name:base.tag(raw) for name,raw in files.items() if name!="SOURCE_FILES.json"})
        files["SOURCE_FILES.json"]=base.wire(manifest)
        for name,raw in files.items():
            if name.endswith(".py"):
                compile(raw,name,"exec")
    return products,base


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("pair-id","continuous-request","resume10-request"):
        parser.add_argument("--"+name,required=True)
    for name in ("science","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    entries,base=derive(args.science,args.pair_id,dict(continuous=args.continuous_request,resume10=args.resume10_request))
    args.out.mkdir(mode=0o700)
    arms={}
    for arm,(scope,files) in entries.items():
        target=args.out/scope["label"]
        target.mkdir(mode=0o700)
        for name,raw in files.items():
            with (target/name).open("xb") as out:
                out.write(raw)
        arms[arm]=dict(scope,manifest=base.tag(files["SOURCE_FILES.json"]))
    result=base.wire(dict(pair_id=args.pair_id,arms=arms,same_pci_protection="v2",GPU_GO=False))
    with (args.out/"PAIR.json").open("xb") as out:
        out.write(result)
    print(json.dumps(dict(pair_manifest=base.tag(result),arms=arms,GPU_GO=False),sort_keys=True))
