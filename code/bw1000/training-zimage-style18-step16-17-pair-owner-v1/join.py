"""Join the two independently accounted arm terminals before reading science evidence."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys
from types import ModuleType, SimpleNamespace


HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from terminal_guard import identity, need, utc


def exact(path, digest, limit):
    info=path.lstat()
    need(path.resolve(strict=True)==path and stat.S_ISREG(info.st_mode) and
         0<info.st_size<=limit and re.fullmatch("[a-f0-9]{64}",digest) is not None,"EXACT_CANONICAL_BOUND_PAIR_FILE")
    stamp=lambda value:(value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns,value.st_ctime_ns)
    with path.open("rb") as stream:
        before=os.fstat(stream.fileno())
        body=stream.read(limit+1)
        after=os.fstat(stream.fileno())
    need(stamp(info)==stamp(before)==stamp(after)==stamp(path.lstat()) and len(body)==info.st_size and
         sha256(body).hexdigest()==digest,"EXACT_STABLE_PAIR_FILE_DIGEST")
    return body


def same_pair(plan, terminals):
    arms=("continuous","resume10")
    need(set(plan["arms"])==set(terminals)==set(arms),"EXACT_PARTICIPATING_PAIR_ARMS")
    scope_ids=[plan["pair_id"],*(plan["arms"][arm]["request"] for arm in arms)]
    need(all(re.fullmatch("[0-9a-f]{32}",value) is not None for value in scope_ids) and
         len({value[:12] for value in scope_ids})==3,"EXACT_DISTINCT_PAIR_AND_ARM_REQUESTS")
    for arm,other in zip(arms,reversed(arms)):
        entry=plan["arms"][arm]
        row=terminals[arm]
        label="t07-style18-step16-17-"+arm+"-"+entry["request"][:12]
        need((entry["label"],entry["pair_arm"],entry["peer_request"], entry["pair_id"])==
             (label,arm,plan["arms"][other]["request"],plan["pair_id"]),"EXACT_PAIRED_CROSS_REQUEST_BINDING")
        identity(row,dict(entry,source_manifest_SHA256=entry["manifest"]["SHA256"]))
        need(row["post_clean"] is True and row["planned_updates"]==(25 if arm=="continuous" else 15)
             and row["actual_GPU_step"][1]==label+"-gpu" and row["actual_post_step"][1]==label+"-post"
             and row["actual_GPU_step"][5]==row["actual_post_step"][5]=="f13r2n07"
             and len(row["PCIs"])==len(set(row["PCIs"]))==8 and
             utc(row["actual_GPU_step"][8])<=utc(row["actual_post_step"][7]),"EXACT_ARM_POST_AND_PLANNED_DENOMINATOR")
    a,b=[terminals[arm] for arm in arms]
    step_ids=[row[k][0] for row in (a,b) for k in ("actual_GPU_step","actual_post_step")]
    need(len(set(step_ids))==4 and a["boot_id_SHA256"]==b["boot_id_SHA256"] and a["PCIs"]==b["PCIs"]
         and (utc(a["actual_post_step"][8])<=utc(b["actual_GPU_step"][7]) or
              utc(b["actual_post_step"][8])<=utc(a["actual_GPU_step"][7])),
         "EXACT_SEQUENTIAL_DISTINCT_SAME_BOOT_ARMS")
    if a["passed"] is b["passed"] is True:
        need(a["physical_PCI"]==b["physical_PCI"] and a["physical_PCI"] in a["PCIs"] and
             a["completed_updates"]==25 and b["completed_updates"]==15,"EXACT_SAME_ASSIGNED_PCI_AND_COMPLETE_PAIR")
        return True
    return False


def bind(name,path,raw):
    module=ModuleType(name)
    module.__file__=str(path)
    exec(compile(raw,str(path),"exec"),vars(module))
    return module


def run(args):
    plan=json.loads(exact(args.plan,args.plan_sha,16384))
    terminals={}
    scope_dirs={}
    policy=compare=None
    for arm,sig in (("continuous",args.continuous_terminal_sha),("resume10",args.resume10_terminal_sha)):
        arm_plan=plan["arms"][arm]
        expected="t07-style18-step16-17-"+arm+"-"+arm_plan["request"][:12]
        need(arm_plan["label"]==expected and re.fullmatch("[0-9a-f]{32}",arm_plan["request"]) is not None,
             "EXACT_ARM_PLAN_LABEL_AND_REQUEST")
        stage=args.stage_root/expected
        root=stage/"work-once"
        raw=exact(stage/"SOURCE_FILES.json",arm_plan["manifest"]["SHA256"],16384)
        manifest=json.loads(raw)
        need(len(raw)==arm_plan["manifest"]["bytes"] and all(manifest[key]==arm_plan[key] for key in (
             "request","pair_id","pair_arm","peer_request","label")),"EXACT_ORIGINAL_STAGED_PAIR_MEMBER")
        term=json.loads(exact(root/"independent-terminal.json",sig,16384))
        admission=json.loads(exact(root/"admission.json",term["admission_SHA256"],16384))
        post=json.loads(exact(stage/"post.json",term["post_SHA256"],16384))
        expected_scope=dict(arm_plan,source_manifest_SHA256=arm_plan["manifest"]["SHA256"])
        identity(admission,expected_scope)
        identity(post,expected_scope)
        need(admission["actual_step"]==term["actual_GPU_step"][0] and post["accounting"]==term["actual_post_step"]
             and term["boot_id_SHA256"]==post["boot_id_SHA256"]==admission["boot_id_SHA256"]
             and term["PCIs"]==post["PCIs"]==admission["PCIs"],"EXACT_REOPENED_POST_AND_GPU_PROVENANCE")
        if term["worker_result_SHA256"] is not None:
            exact(root/arm/"worker-result.json",term["worker_result_SHA256"],65536)
        scope_dirs[arm]=root/arm
        terminals[arm]=term
        if arm=="continuous":
            def source(name):
                path=stage/name
                return bind("style18_pair_"+name,path,exact(path,manifest["files"][name]["SHA256"],65536))
            policy,compare=source("resume10_policy.py"),source("compare.py")
    qualified=same_pair(plan,terminals)
    result=dict(pair_id=plan["pair_id"],planned_updates=40,
                completed_updates={k:v["completed_updates"] for k,v in terminals.items()},
                two_full_arms_and_independent_posts=qualified,
                terminal_SHA256s=[args.continuous_terminal_sha,args.resume10_terminal_sha],
                comparison=None,formal_recovery_claim=False)
    if qualified:
        result["comparison"]=compare.compare(SimpleNamespace(original=args.original,**scope_dirs),policy)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("plan","stage-root","original","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    for key in ("plan-sha","continuous-terminal-sha","resume10-terminal-sha"):
        parser.add_argument("--"+key,required=True)
    args=parser.parse_args()
    result=run(args)
    with args.output.open("x",encoding="utf-8") as out:
        json.dump(result,out,sort_keys=True,allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
