"""Render an exact supervised GLM stage on the qualified project topology."""

from argparse import ArgumentParser
from hashlib import sha256
import ipaddress
import json
import os
from pathlib import Path
import socket

from render_glm53_pp2_ep32_real_weight_load import (
    APPTAINER, CONTAINER, FRAMEWORK, HOST_PYTHON, MODEL, PLAN, expand,
    pinned_json, require_host_scope, route_interface,
)


BASE = "results/glm53-native-original-bf16-pp2-ep32-sft-v1"
INPUT = "results/glm53-official-sft-two-update-inputs-cpu-v1/first-two-optimizer-batches.private.jsonl"
INPUT_SHA = "851d11f7edd6a4bca3c4206d9e4c936b3a5dff95c9dbafc76812ab8358b37d7b"
PROVIDER = "incoming/100b-glm53-official-bf16-first-attention-cpu-8f2c074d-v1/site"
RESIDENCY = "results/glm53-native-original-bf16-pp2-ep32-residency-v1/terminal.json"
RESIDENCY_SHA = "6e9e4211e0fb3d02cf5a8c4f8cb25923c28773dc9b9731fe1460f1c89282ed3f"


def train_scope(project, binding):
    step=binding["update"]
    if step not in (1,2):
        raise ValueError("The qualified checkpoint smoke covers precisely two real updates")
    proof=pinned_json(project/RESIDENCY,RESIDENCY_SHA)
    if (proof["state"]!="RAW_ORIGINAL_RESIDENCY_VERIFIED" or proof["slurm"]!="1103606.7857"
            or proof["device_allocation_count"]!=64 or proof["minimum_rank_free_bytes"]<8<<30):
        raise ValueError("The original physical rank/weight residency proof does not cover this smoke")
    if sha256((project/INPUT).read_bytes()).hexdigest()!=INPUT_SHA:
        raise ValueError("Original official SFT token and loss-mask inputs differ")
    for relative,expected in binding["sources"].items():
        path=Path(__file__).resolve().with_name(relative)
        if sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError("Original training source changed after admission")
    if step==1 and binding.get("resume") is not None:
        raise ValueError("Update one starts cold from initial frozen checkpoint")
    if step==2:
        prior=pinned_json(project/BASE/"step1/checkpoint-manifest.json",binding["resume"])
        if prior["update"]!=1 or prior["device_ranks"]!=64 or prior["data_sha256"]!=INPUT_SHA:
            raise ValueError("The original CP1 cannot be replayed into a different sample or topology")
    return project/BASE/f"step{step}"


def render(project,path,binding,checksum):
    require_host_scope(project,binding)
    out=train_scope(project,binding)
    if out.exists() or out.is_symlink():
        raise ValueError("Already reserved or consumed exact original optimizer update")
    nodes=",".join(binding["nodes"])
    if expand(nodes)!=binding["nodes"]:
        raise ValueError("The Slurm host order differs from the approved rank binding")
    return ["srun",f'--jobid={binding["parent"]}',"--nodes=8","--ntasks=8","--ntasks-per-node=1","--exact",
            "--gres=dcu:8","--kill-on-bad-exit=1","--immediate=20",f"--nodelist={nodes}",
            f'--job-name=glm53-original-sft-pp2-ep32-step{binding["update"]}-v1',
            f'--time={binding["minutes"]}',f'--mem={binding["memory_mib"]}M',
            HOST_PYTHON,"-B",str(Path(__file__).resolve()),"node",str(project),str(path),"--bind-sha",checksum]


def node(project,binding):
    hosts=binding["nodes"]
    ordinal=int(os.environ["SLURM_NODEID"])
    if (expand(os.environ["SLURM_STEP_NODELIST"])!=hosts or os.environ["SLURMD_NODENAME"]!=hosts[ordinal]
            or os.environ["SLURM_JOB_ID"]!=binding["parent"] or not os.environ["SLURM_STEP_ID"].isdecimal()):
        raise ValueError("The actual eight-node 64-rank computation topology differs")
    output=train_scope(project,binding)
    if not output.is_dir() or output.is_symlink():
        raise ValueError("The original host launcher must reserve one physical output")
    master=socket.getaddrinfo(hosts[0],None,socket.AF_INET,socket.SOCK_STREAM)[0][4][0]
    if not ipaddress.ip_address(master).is_private:
        raise ValueError("Require the qualified native private route")
    nic=route_interface(hosts[1 if ordinal==0 else 0])
    p=binding["port"]
    if ordinal==0:
        with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as listener:
            listener.bind((master,p))
    code=Path(__file__).resolve().parent
    args=["--model",str(project/MODEL),"--plan",str(project/PLAN),"--inputs",str(project/INPUT),
          "--output",str(output),"--hosts",*hosts,"--update",str(binding["update"])]
    sources=[code,*(project/x for x in (MODEL,PLAN,RESIDENCY,INPUT,PROVIDER,FRAMEWORK))]
    if binding["update"]==2:
        cp=project/BASE/"step1"
        sources.append(cp)
        args.extend(["--resume",str(cp),"--resume-sha",binding["resume"]])
    mounts=[f"{x}:{x}:ro" for x in sources]
    mounts.extend((f"{output}:{output}:rw","/opt/hyhal:/opt/hyhal:ro"))
    command=[APPTAINER,"exec","--rocm","--no-home","--no-mount","hostfs,cwd,bind-paths","--bind",",".join(mounts),
           str(project/CONTAINER),"/bin/bash","-c",'set -e; source /opt/dtk/env.sh; exec "$@"',
           "glm53-real-training","env",f"NCCL_SOCKET_IFNAME={nic}",f"GLOO_SOCKET_IFNAME={nic}",
           "OMP_NUM_THREADS=1","TORCH_NCCL_ASYNC_ERROR_HANDLING=1","HF_HUB_OFFLINE=1",
           f"PYTHONPATH={project/PROVIDER}:{project/FRAMEWORK}",
           "/usr/bin/python3","-B","-m","torch.distributed.run","--rdzv_backend=static","--nnodes=8",
           "--nproc_per_node=8",f"--node_rank={ordinal}",f"--master_addr={master}",f"--master_port={p}",
           str(code/"train_glm53_pp2_ep32_two_updates.py"),*args]
    clean={k:v for k,v in os.environ.items() if k not in ("APPTAINER_BIND","APPTAINER_BINDPATH","APPTAINER_MOUNT",
           "SINGULARITY_BIND","SINGULARITY_BINDPATH","SINGULARITY_MOUNT")}
    os.chdir("/")
    os.execve(APPTAINER,command,clean)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("render","node"))
    cli.add_argument("project",type=Path)
    cli.add_argument("binding",type=Path)
    cli.add_argument("--bind-sha",required=True)
    a=cli.parse_args()
    project=a.project.resolve(strict=True)
    binding=pinned_json(a.binding,a.bind_sha)
    if a.mode=="render":
        print(json.dumps({"state":"RENDERED_NO_SUBMISSION","argv":render(project,a.binding,binding,a.bind_sha)},sort_keys=True))
    else:
        node(project,binding)


if __name__=="__main__":
    main()
