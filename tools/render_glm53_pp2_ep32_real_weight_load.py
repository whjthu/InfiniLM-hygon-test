"""Render and run the frozen native worker for GLM-5.3 64-DCU raw residency."""

from argparse import ArgumentParser
from hashlib import sha256
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import subprocess

from validate_native_llm_multinode_collectives import route_interface


MODEL = "datasets/models/GLM-5.3-BF16/abf42e6c0e53bc29a875511301e7b7fcd220315b"
PLAN = "results/glm53-original-bf16-pp2-ep32-rank-manifest-v1"
PLAN_SHA = "5a762168a7a61bd86da8c6d66b36595ab30874d6e201491fed644d23b6bb19c7"
FRAMEWORK = "results/training-qwen-a68952c-swift-initial-CPU-v1/framework"
CONTAINER = "containers/dtk26-sandbox-r1"
APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
HOST_PYTHON = "/usr/local/python3.12/bin/python3"
OUTPUT = "results/glm53-native-original-bf16-pp2-ep32-residency-v1"
JOB_NAME = "glm53-native-bf16-pp2-ep32-all-rank-residency-v1"


def pinned_json(path, checksum):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=checksum:
        raise ValueError("The original native load binding bytes changed")
    return json.loads(raw)


def call(*args):
    return subprocess.run(args,text=True,capture_output=True,check=True,timeout=12,
                          env={**os.environ,"LC_ALL":"C","TZ":"UTC"}).stdout


def expand(nodes):
    return call("scontrol","show","hostnames",nodes).splitlines()


def row(text):
    return dict(re.findall(r"([A-Za-z0-9_]+)=([^ ]*)",text))


def require_host_scope(project,binding):
    hosts=binding["nodes"]
    parent=binding["parent"]
    if (not re.fullmatch(r"\d+", parent) or len(hosts)!=8 or len(set(hosts))!=8
            or not all(re.fullmatch(r"[A-Za-z0-9-]+",host) for host in hosts)
            or not 1024<=binding["port"]<=65535 or binding["memory_mib"]!=160000
            or binding["minutes"]!=120):
        raise ValueError("Require the one approved eight-node, 64-DCU native load scope")
    checked = row(call("scontrol","show","job","-o",parent))
    if (checked["JobState"]!="RUNNING" or int(re.search(r"\((\d+)\)",checked["UserId"])[1])!=os.getuid()
            or not set(hosts)<=set(expand(checked["NodeList"]))):
        raise ValueError("The selected nodes are no longer within the owned Slurm parent")
    for host in hosts:
        machine=row(call("scontrol","show","node",host,"-o"))
        if ("gres/dcu=8" not in machine["CfgTRES"].split(",") or
                any(word in machine["State"] for word in ("DOWN","DRAIN","FAIL","UNKNOWN","MAINT"))):
            raise ValueError(f"The original approved node is not a healthy eight-DCU compute node: {host}")
    for record in map(row,call("scontrol","show","step","-o",parent).splitlines()):
        if (record.get("State") in ("RUNNING","COMPLETING") and
                record.get("Name") not in ("extern","batch","workbench-node-heartbeat-v1") and
                set(hosts).intersection(expand(record["NodeList"]))):
            raise ValueError("An active original native step conflicts with the exact approved topology")
    plan=pinned_json(project/PLAN/"manifest.json",PLAN_SHA)
    if len(plan["ranks"])!=64 or plan["global_mtp_members"]!=791:
        raise ValueError("The actual complete original weight plan is missing")


def render(project, path, checksum, binding):
    require_host_scope(project,binding)
    if (project/OUTPUT).exists() or (project/OUTPUT).is_symlink():
        raise ValueError("The exact original residency attempt needs a fresh output")
    node_list=",".join(binding["nodes"])
    if expand(node_list)!=binding["nodes"]:
        raise ValueError("Freeze the same hostname order presented by Slurm")
    return ["srun",f'--jobid={binding["parent"]}',"--nodes=8","--ntasks=8","--ntasks-per-node=1","--exact",
            "--gres=dcu:8","--kill-on-bad-exit=1","--immediate=20",f'--nodelist={node_list}',f'--job-name={JOB_NAME}',
            f'--time={binding["minutes"]}',f'--mem={binding["memory_mib"]}M',HOST_PYTHON,"-B",str(Path(__file__).resolve()),
            "node",str(project),str(path),"--bind-sha",checksum]


def native(project,binding):
    hosts=binding["nodes"]
    step=expand(os.environ["SLURM_STEP_NODELIST"])
    ordinal=int(os.environ["SLURM_NODEID"])
    if (step!=hosts or os.environ["SLURMD_NODENAME"]!=hosts[ordinal] or os.environ["SLURM_JOB_ID"]!=binding["parent"]
            or not os.environ["SLURM_STEP_ID"].isdecimal()):
        raise ValueError("Actual native step and frozen rank coordinates differ")
    host=hosts[0]
    master=socket.getaddrinfo(host,None,socket.AF_INET,socket.SOCK_STREAM)[0][4][0]
    if not ipaddress.ip_address(master).is_private:
        raise ValueError("Use only the independently qualified cluster-internal route")
    interface=route_interface(hosts[1 if ordinal==0 else 0])
    port=binding["port"]
    if ordinal==0:
        with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as listener:
            listener.bind((master,port))
    source=Path(__file__).resolve().parent
    root=project/OUTPUT
    model=project/MODEL
    plan=project/PLAN
    runtime=project/FRAMEWORK
    with (root/f"node{ordinal:02d}.json").open("x",encoding="utf-8") as f:
        json.dump({"slurm":os.environ["SLURM_JOB_ID"]+"."+os.environ["SLURM_STEP_ID"],"node":hosts[ordinal],
                   "rank_offset":ordinal*8,"interface":interface},f,sort_keys=True)
        f.write("\n")
    binds=[f"{p}:{p}:ro" for p in (source,model,plan,runtime)]
    binds.extend((f"{root}:{root}:rw","/opt/hyhal:/opt/hyhal:ro"))
    command=[APPTAINER,"exec","--rocm","--no-home","--no-mount","hostfs,cwd,bind-paths",
             "--bind",",".join(binds),str(project/CONTAINER),"/bin/bash","-c",'set -e; source /opt/dtk/env.sh; exec "$@"',
             "real-glm53-rank-load","env",f"NCCL_SOCKET_IFNAME={interface}",f"GLOO_SOCKET_IFNAME={interface}",
             "OMP_NUM_THREADS=1","TORCH_NCCL_ASYNC_ERROR_HANDLING=1",f"PYTHONPATH={runtime}",
             "/usr/bin/python3","-B","-m","torch.distributed.run","--rdzv_backend=static","--nnodes=8","--nproc_per_node=8",
             f"--node_rank={ordinal}",f"--master_addr={master}",f"--master_port={port}",
             str(source/"materialize_glm53_pp2_ep32_rank_weights.py"),"--model",str(model),"--plan",str(plan),
             "--plan-sha",PLAN_SHA,"--output",str(root),"--hosts",*hosts]
    env={k:v for k,v in os.environ.items() if k not in ("APPTAINER_BIND","APPTAINER_BINDPATH","APPTAINER_MOUNT",
         "SINGULARITY_BIND","SINGULARITY_BINDPATH","SINGULARITY_MOUNT")}
    os.chdir("/")
    os.execve(APPTAINER,command,env)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("render","node"))
    cli.add_argument("project",type=Path)
    cli.add_argument("binding",type=Path)
    cli.add_argument("--bind-sha",required=True)
    args=cli.parse_args()
    project=args.project.resolve(strict=True)
    binding=pinned_json(args.binding,args.bind_sha)
    if args.mode=="render":
        print(json.dumps({"state":"RENDERED_NO_SUBMISSION","argv":render(project,args.binding,args.bind_sha,binding)},sort_keys=True))
    else:
        native(project,binding)


if __name__=="__main__":
    main()
