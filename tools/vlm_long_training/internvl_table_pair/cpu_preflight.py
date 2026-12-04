"""Prepare the copy-free table scope and run one no-GRES processor-only qualification."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

from prepare import APP, NODE, PARENT, deny_roots, contains, prepare, save, verify_model


def run(project, package, suite):
    result=prepare(project,package,suite)
    runtime=json.loads((suite/"runtime.json").read_bytes())
    model=Path(runtime["model"])
    index=package/"model-size-index.json"
    save(index,{k:v["bytes"] for k,v in verify_model(project,model).items()})
    denied=deny_roots(project)
    bind={}
    def add(source,target):
        source=Path(source).resolve(strict=True)
        target=Path(target)
        if not target.is_absolute() or any(contains(source,root) or contains(target,root) for root in denied):
            raise ValueError("The processor container would expose an evaluation path")
        if target in bind and bind[target]!=source:
            raise ValueError("Conflicting read-only mount source")
        bind[target]=source
    for k,v in runtime["bind_ro"].items():
        add(k,v)
    for r in (package,suite/"candidate/data",suite/"control/data",runtime["isolated_training_view"]["media"]):
        add(r,r)
    args=["srun","--threads=1","--verbose",f"--jobid={PARENT}","--nodes=1","--ntasks=1","--exact","--gres=none",
        "--mem=8192M","--time=3","--immediate=8",f"--nodelist={NODE}","--job-name=internvl-table-pair-native-mount-cpu-v1",
        APP,"exec","--contain","--no-home","--no-mount","hostfs,cwd,bind-paths","--pwd","/","--bind",
        ",".join([f"{source}:{tar}:ro" for tar,source in bind.items()]+["/opt/hyhal:/opt/hyhal:ro"]),
        runtime["container"],"/bin/bash","-c",'set -e; source /opt/dtk/env.sh; exec "$@"',
        "internvl-table-native-check","env","PYTHONNOUSERSITE=1","HF_HUB_OFFLINE=1","TRANSFORMERS_OFFLINE=1","MODELSCOPE_OFFLINE=1",
        "CUDA_VISIBLE_DEVICES=","HIP_VISIBLE_DEVICES=","ROCR_VISIBLE_DEVICES=","OMP_NUM_THREADS=2",
        "PYTHONPATH="+":".join(runtime["pythonpath"]),"python3","-B",str(package/"native_cpu.py"),
        "--model",str(model),"--model-index",str(index),"--arms",str(suite/"candidate/data"),str(suite/"control/data"),
        "--blind",*map(str,denied)]
    save(suite/"native-cpu-intent.json",{"argv":args,"actual_cards_requested":0})
    with (suite/"native-cpu.stdout").open("xb") as stdout,(suite/"native-cpu.stderr").open("xb") as stderr:
        completed=subprocess.run(args,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,timeout=178)
    stdout=(suite/"native-cpu.stdout").read_bytes()
    stderr=(suite/"native-cpu.stderr").read_bytes()
    rows=[]
    for line in stdout.splitlines():
        if line.startswith(b"{"):
            rows.append(json.loads(line))
    report={"host_proof":result,"returncode":completed.returncode,"stdout_sha256":sha256(stdout).hexdigest(),
        "stderr_sha256":sha256(stderr).hexdigest(),"native_records":rows,
        "native_step_candidates":sorted(set(re.findall(r"StepId=("+PARENT+r"\.\d+)",stderr.decode(errors="replace"))))}
    save(suite/"native-cpu-result.json",report)
    print(json.dumps(report,sort_keys=True))
    return completed.returncode


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for n in ("project","package","suite"):
        p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    raise SystemExit(run(a.project,a.package,a.suite))
