"""Run the original FSD50K 25-step training or one permitted checkpoint continuation."""

from argparse import ArgumentParser
import ctypes
import json
import os
from pathlib import Path
import re
import socket
import sys

from audio_release_preflight import checksum, pinned


def inventory(plan):
    import torch

    step=os.environ.get("SLURM_STEP_ID","")
    node=socket.gethostname().split(".",1)[0]
    parent=os.environ.get("SLURM_JOB_ID","")
    if (parent!=plan["parent"] or not step.isdecimal() or node!=plan["node"] or os.environ["SLURM_NTASKS"]!="1"
            or torch.cuda.device_count()!=4 or torch.version.hip!=plan["hip"]):
        raise ValueError("Expected the exact numbered single-node four-DCU HIP step")
    indices=[]
    for part in os.environ["SLURM_STEP_GPUS"].split(","):
        if not re.fullmatch(r"\d+(?:-\d+)?",part):
            raise ValueError("Invalid actual Slurm DCU roster")
        ends=list(map(int,part.split("-")))
        indices.extend(range(ends[0],ends[-1]+1))
    if len(indices)!=4 or len(set(indices))!=4:
        raise ValueError("Exactly four unique Slurm DCU entries are required")
    bind=ctypes.CDLL("libamdhip64.so")
    cards=[]
    for rank in range(4):
        slot=ctypes.create_string_buffer(32)
        result=bind.hipDeviceGetPCIBusId(slot,len(slot),rank)
        pci=slot.value.decode("ascii")
        if result or not re.fullmatch(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]",pci):
            raise ValueError("HIP could not report a unique physical bus")
        cards.append(pci)
    if len(set(cards))!=4:
        raise ValueError("Physical PCI list contains duplicates")
    return {"step":f"{parent}.{step}","node":node,"slurm_dcu_indices":indices,"pci":cards}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("plan",type=Path)
    parser.add_argument("authorization",type=Path)
    parser.add_argument("stage",type=Path)
    parser.add_argument("release",type=Path)
    parser.add_argument("control",type=Path)
    parser.add_argument("--plan-sha",required=True)
    parser.add_argument("--authorization-sha",required=True)
    parser.add_argument("--phase",choices=("fresh25","resume26"),required=True)
    parser.add_argument("--checkpoint25-sha")
    args=parser.parse_args()
    plan=json.loads(pinned(args.plan,args.plan_sha).read_bytes())
    authority=json.loads(pinned(args.authorization,args.authorization_sha).read_bytes())
    if (authority["decision"]!="approved_fsd50k_25_plus_1_only" or authority["execution_plan_sha256"]!=args.plan_sha
            or authority["authorized_phases"]!={"fresh25":25,"resume26":1}
            or authority["actual_total_waveform_presentations"]!=832):
        raise ValueError("Expected independent authorization for exactly 25 fresh and one continuation update")
    for name,pin in plan["staged_sources"].items():
        pinned(args.stage/name,pin)
    pinned(args.release/"receipt.json",plan["release_sha256"])
    for member in ("test.jsonl","test","gold.private.jsonl"):
        if (args.release/member).exists():
            raise ValueError("Held-out material must not be mounted in the trainer")
    output=Path(plan["training_output"])
    physical=inventory(plan)
    if args.phase=="fresh25":
        if output.exists() or args.checkpoint25_sha:
            raise ValueError("Unique output is required for the initial 25 updates")
    else:
        import torch
        original=json.loads((args.control/"fresh25-device.json").read_bytes())
        native=json.loads((args.control/"fresh25-native-terminal.json").read_bytes())
        if (original["step"]==physical["step"] or original["pci"]!=physical["pci"]
                or original["slurm_dcu_indices"]!=physical["slurm_dcu_indices"]
                or native["step"]!=original["step"] or native["state"]!="COMPLETED" or native["exit_code"]!="0:0"):
            raise ValueError("The new Slurm step must continue the same actual four cards after CP25 terminal")
        if not args.checkpoint25_sha:
            raise ValueError("Bind the original persistent CP25 before restart")
        archive=pinned(args.control/"checkpoint-25.pt",args.checkpoint25_sha)
        pinned(output/"latest.pt",args.checkpoint25_sha)
        loaded=torch.load(archive,map_location="cpu",weights_only=True)
        if (loaded["step"]!=25 or loaded["config"]["epochs"]!=24 or loaded["config"]["global_batch"]!=32
                or loaded["scheduler"]["last_epoch"]!=25 or loaded["scheduler"]["T_max"]!=11112
                or (loaded["epoch"],loaded["batch"])!=(0,25) or not loaded["optimizer"]["state"]):
            raise ValueError("Actual checkpoint content is not the intended exact resumed cursor")
    with (args.control/(args.phase+"-device.json")).open("x",encoding="utf-8") as f:
        json.dump(physical,f,sort_keys=True)
    target=25 if args.phase=="fresh25" else 26
    argv=[sys.executable,"-B","-m","torch.distributed.run","--rdzv-backend=static","--master-addr=127.0.0.1",
          "--master-port="+str(plan["port"]),"--nnodes=1","--nproc-per-node=4",str(args.stage/"train.py"),
          "--release",str(args.release),"--out",str(output),"--epochs","24","--global-batch","32",
          "--expected-devices","4","--seed","61204","--learning-rate","0.0003","--workers","0","--pause-after",str(target)]
    if args.phase=="resume26":
        argv.append("--resume")
    os.execv(argv[0],argv)


if __name__=="__main__":
    main()
