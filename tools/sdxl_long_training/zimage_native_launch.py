"""Admit or launch an exact Slurm placement for the native Z-Image trainer."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
from time import monotonic, sleep

from data import digest, write
from zimage_native_sft import pinned_json


PYTHON = "/usr/local/python3.12/bin/python3"
APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"


def query(*args):
    return subprocess.check_output(args,text=True,timeout=15).splitlines()


def fields(line):
    return dict(word.split("=",1) for word in line.split() if "=" in word)


def shared_fs():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from training_pipeline_contracts import need_shared_storage
    return need_shared_storage


def launch_bindings(claim, output, sources, recipe, checkpoint):
    project = Path(claim["project"])
    pairs = [
        (sources,"/art-tools","ro"),
        (recipe,"/art-recipe.json","ro"),
        (output,str(output),"rw"),
        (project/"results/training-zimage-native-checkout-import-v1/source","/native-source","ro"),
        (project/"results/training-zimage-native-checkout-import-v2/site","/zimage-compat","ro"),
        (project/"results/training-zimage-target-native-meta-CPU-v2/dependencies/site","/zimage-runtime","ro"),
        (project/"results/training-t06-sdxl-runtime-v1","/training-runtime","ro"),
        (project/"results/training-zimage-modelscope-whole-runtime-v2/runtime","/sealed-runtime","ro"),
        (Path("/usr/local/hyhal"),"/opt/hyhal","ro"),
        (Path(claim["csv_release"]),claim["csv_release"],"ro"),
        (Path(claim["original_images"]),claim["original_images"],"ro"),
    ]
    if checkpoint is not None:
        pairs.append((checkpoint,"/previous-checkpoint","ro"))
    return pairs


def work(claim_path, claim_sha):
    claim = pinned_json(claim_path,claim_sha)
    actual_node = socket.gethostname().split(".")[0]
    if (actual_node not in claim["nodes"] or int(os.environ["SLURM_NTASKS"]) != len(claim["nodes"])
            or os.environ["SLURM_JOB_ID"] != claim["parent"]
            or not os.environ.get("SLURM_STEP_ID","").isdecimal()):
        raise ValueError("Native worker is outside the admitted Slurm role")
    rank = claim["nodes"].index(actual_node)
    recipe, output, sources = (Path(claim[key]) for key in ("recipe","output","sources"))
    previous = Path(claim["checkpoint"]) if claim["checkpoint"] else None
    pairs = launch_bindings(claim,output,sources,recipe,previous)
    bounds = ",".join(f"{src}:{dst}:{mode}" for src,dst,mode in pairs)
    runtime_path = "/art-tools:/native-source:/zimage-compat:/zimage-runtime:/training-runtime/site"
    env = {"PYTHONPATH":runtime_path,"PYTHONNOUSERSITE":"1","PYTHONDONTWRITEBYTECODE":"1",
           "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","OMP_NUM_THREADS":"1",
           "ZIMAGE_RUN_CACHE":str(output/"cache")}
    command = ["/usr/bin/python3","-B","-u","-m","torch.distributed.run",
               "--nnodes",str(len(claim["nodes"])),"--nproc-per-node","8","--node-rank",str(rank),
               "--master-addr",claim["nodes"][0],"--master-port",str(claim["port"]),
               "/art-tools/sdxl_long_training/zimage_native_sft.py","/art-recipe.json",str(output/"training"),
               "--recipe-sha",claim["recipe_sha256"]]
    if claim["stop_after"] is not None:
        command.extend(("--stop-after",str(claim["stop_after"])))
    if previous is not None:
        command.extend(("--checkpoint","/previous-checkpoint","--checkpoint-sha",claim["checkpoint_sha256"]))
    if rank == 0:
        write(output/"submission.json", {"step":f"{claim['parent']}.{os.environ['SLURM_STEP_ID']}",
                                        "label":claim["label"],"nodes":claim["nodes"]})
    shell = "set -e; source /opt/dtk/env.sh; exec "+shlex.join(
        ["env",*(f"{key}={value}" for key,value in env.items()),*command])
    os.execv(APPTAINER,[APPTAINER,"exec","--rocm","--no-home","--bind",bounds,claim["sandbox"],"/bin/bash","-c",shell])


def admit(args):
    project,sources = args.project.resolve(strict=True),args.sources.resolve(strict=True)
    recipe, output = args.recipe.resolve(strict=True),args.output.resolve()
    if not all(path.is_relative_to(project) for path in (sources,recipe,output)):
        raise ValueError("Place source and output under the same shared project filesystem")
    shared_fs()(output.parent)
    configuration = pinned_json(recipe,args.recipe_sha)
    if (configuration["world"]!=8*len(args.nodes) or configuration["slurm_parent"]!=args.parent
            or len(args.nodes)!=len(set(args.nodes)) or output.exists() or output.is_symlink()
            or not re.fullmatch(r"[A-Za-z0-9-]{1,75}",output.name)):
        raise ValueError("Duplicate output, invalid placement or recipe/topology differs")
    hold = set()
    for filename,state in (("user-slurm-node-holds.json","HELD_BY_USER"),
                           ("infiniops-slurm-node-hold.json","HELD_FOR_INFINIOPS")):
        record = json.loads((args.holds/filename).read_bytes())
        if record["state"] == state:
            hold.update(record["nodes"])
    previous = args.checkpoint.resolve(strict=True) if args.checkpoint else None
    if previous is not None:
        if not args.checkpoint_sha or not previous.is_relative_to(project):
            raise ValueError("Resume requires the exact previous shared checkpoint")
        pinned_json(previous/"complete.json",args.checkpoint_sha)
    csv_root = Path(configuration["csv_release"]).resolve(strict=True)
    data = pinned_json(csv_root/"receipt.json",configuration["csv_release_sha"])
    if not Path(data["data_root"]).resolve(strict=True).is_relative_to(project):
        raise ValueError("Original training media lies outside the project")
    published = pinned_json(args.source_manifest,args.source_manifest_sha)
    matches = all((sources/key).resolve(strict=True).is_relative_to(sources)
                  and digest(sources/key)==value for key,value in published.items())
    if not matches:
        raise ValueError("The staged source pins differ")
    claim = {
        "project":str(project),"output":str(output),"sources":str(sources),"recipe":str(recipe),
        "recipe_sha256":args.recipe_sha,"parent":args.parent,"nodes":args.nodes,"port":args.port,
        "label":"zimage-native-"+output.name,"minutes":args.minutes,"stop_after":args.stop_after,
        "checkpoint":str(previous) if previous else None,"checkpoint_sha256":args.checkpoint_sha,
        "csv_release":str(csv_root),"original_images":data["data_root"],
        "sandbox":str(project/"containers/dtk26-sandbox-r1"),
    }
    parents = query("scontrol","show","job","-o",args.parent)
    placement = fields(parents[0])
    allocated = set(query("scontrol","show","hostnames",placement["NodeList"]))
    if placement["JobState"]!="RUNNING" or not set(args.nodes)<=allocated-hold:
        raise ValueError("Owned running Slurm allocation or project reservations differ")
    step_fields = map(fields,query("scontrol","show","step","-o",args.parent))
    for step in step_fields:
        if (step.get("Name")==claim["label"] or (step.get("State") in {"RUNNING","COMPLETING","PENDING"}
                and "gres/dcu=" in step.get("TRES","")
                and set(query("scontrol","show","hostnames",step["NodeList"]))&set(args.nodes))):
            raise ValueError("An active native step owns at least one requested node or the exact label")
    history = query("sacct","-nP","-S","now-2days","-j",args.parent,"-o","JobIDRaw,JobName%110,State")
    if any(row.split("|")[1]==claim["label"] for row in history if "|" in row):
        raise ValueError("This label was already attempted; inspect its existing evidence")
    bindings = launch_bindings(claim,output,sources,recipe,previous)
    if not all(src.exists() for src,_,_ in bindings if src != output):
        raise ValueError("One of the frozen runtime mounts is absent")
    return claim


def main():
    if sys.argv[1:2] == ["worker"]:
        return work(Path(sys.argv[2]),sys.argv[3])
    p = ArgumentParser(description=__doc__)
    for name in ("project","sources","recipe","output"):
        p.add_argument(name,type=Path)
    for name in ("parent","recipe-sha","source-manifest-sha"):
        p.add_argument("--"+name,required=True)
    for name in ("source-manifest","holds"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--nodes",nargs="+",required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--minutes",type=int,required=True)
    p.add_argument("--stop-after",type=int)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--checkpoint-sha")
    p.add_argument("--preflight-only",action="store_true")
    a = p.parse_args()
    if not 1024 <= a.port <= 65535 or not 1 <= a.minutes <= 1440:
        raise ValueError("Expected bounded Slurm placement and rendezvous")
    claim = admit(a)
    if a.preflight_only:
        print(json.dumps(claim,sort_keys=True))
        return
    output = Path(claim["output"])
    output.mkdir(mode=0o700)
    (output/"cache").mkdir(mode=0o700)
    evidence = output/"launch-intent.json"
    write(evidence,claim)
    nodes = claim["nodes"]
    argv = ["srun",f"--jobid={claim['parent']}",f"--job-name={claim['label']}",f"--nodes={len(nodes)}",
            f"--ntasks={len(nodes)}","--ntasks-per-node=1","--gres=dcu:8","--mem=224000M",
            "--exclusive","--kill-on-bad-exit=1","--immediate=45",f"--time={claim['minutes']}",
            f"--nodelist={','.join(nodes)}",f"--output={output}/%N.stdout",f"--error={output}/%N.stderr",
            PYTHON,"-B",str(Path(__file__).resolve()),"worker",str(evidence),digest(evidence)]
    subprocess.run(argv,check=True)
    completed = json.loads((output/"submission.json").read_bytes())
    if not (output/"training/training-result.json").is_file():
        raise ValueError("The actual native training receipt is absent")
    deadline = monotonic()+40
    while monotonic()<deadline:
        rows = query("sacct","-nP","-j",completed["step"],"-o","JobIDRaw,State,ExitCode")
        if rows.count(completed["step"]+"|COMPLETED|0:0")==1:
            return
        sleep(2)
    raise ValueError("A clean original Slurm result was not observed after the job returned")


if __name__=="__main__":
    main()
