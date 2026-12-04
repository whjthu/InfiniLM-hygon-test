"""Resume the original FSD50K CP26 to the exact approved stopping update."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from audio_release_preflight import pinned
from run_fsd50k_residual96_step import inventory


def validate(plan, plan_sha, data, execution, data_sha):
    shape=plan["launch"]
    dose=plan["dose"]
    signed=data["dose"]
    target=dose.get("stopping_update",11112)
    decisions={1852:"approved_fsd50k_first1852_continue_cp26",11112:"approved_fsd50k_formal_continue_cp26"}
    if target not in decisions:
        raise ValueError("Only the first four epochs or original full training are supported")
    remaining=target-26
    samples=remaining*32
    if (data["decision"]!="authorized_for_requested_dose" or data["formal_training_authorized"] is not True
            or data["plan_sha256"]!=plan_sha or data["initial_step"]!=26
            or data["source_checkpoint_sha256"]!=plan["original_training"]["checkpoint26_sha256"]
            or data["release_sha256"]!=plan["data"]["release_sha256"] or data["train_sha256"]!=plan["data"]["train_sha256"]
            or signed["devices"]!=4 or signed["effective_batch"]!=32 or signed["remaining_updates"]!=remaining
            or signed["sample_presentations"]!=samples or data["heldout_mount_authorized"] is not False
            or (target!=11112 and signed.get("stopping_update")!=target)):
        raise ValueError("The exact additional dose and CP26 data-use approval are required")
    if (execution["decision"]!=decisions[target] or execution["plan_sha256"]!=plan_sha
            or execution["data_use_sha256"]!=data_sha or execution["parent"]!=shape["parent"]
            or execution["node"]!=shape["candidate_node"] or execution["cards"]!=4
            or execution["max_minutes"]!=shape["max_minutes"]
            or execution["ordered_pcis"]!=shape["original_pci_order"] or execution["numeric_rendezvous"]!="127.0.0.1:40943"
            or datetime.now(timezone.utc)>=datetime.fromisoformat(execution["valid_until"])
            or dose["total_updates"]!=11112 or dose["remaining_updates"]!=remaining
            or dose["requested_additional_waveform_presentations"]!=samples
            or (target!=11112 and execution.get("stopping_update")!=target)):
        raise ValueError("The exact published formal execution decision is required")
    return target


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("plan","data_use","execution_approval","sources","release","output"):
        p.add_argument(name,type=Path,metavar=name.replace("_","-"))
    for name in ("plan","data-use","execution-approval"):
        p.add_argument(f"--{name}-sha256",required=True)
    args=p.parse_args()
    plan=json.loads(pinned(args.plan,args.plan_sha256).read_bytes())
    data=json.loads(pinned(args.data_use,args.data_use_sha256).read_bytes())
    execution=json.loads(pinned(args.execution_approval,args.execution_approval_sha256).read_bytes())
    target=validate(plan,args.plan_sha256,data,execution,args.data_use_sha256)
    launch=plan["launch"]
    devices=inventory({"parent":launch["parent"],"node":launch["candidate_node"],"hip":"6.3.26113"})
    if (devices["pci"]!=launch["original_pci_order"] or devices["slurm_dcu_indices"]!=[0,1,2,3]
            or devices["step"] in (plan["original_training"]["initial_step"],plan["original_training"]["resume_step"])):
        raise ValueError("Formal continuation requires a new original-topology four-DCU step")
    if any((args.release/member).exists() for member in ("test","test.jsonl","gold.private.jsonl","assets.private.jsonl")):
        raise ValueError("The trainer must not see independent test or private targets")
    pinned(args.release/"receipt.json",plan["data"]["release_sha256"])
    pinned(args.release/"train.jsonl",plan["data"]["train_sha256"])
    pinned(args.release/"dev.jsonl",plan["data"]["dev_sha256"])
    training=args.output/"model"
    if not args.output.as_posix().endswith("/"+launch["output"]) or (training/"model.pt").exists():
        raise ValueError("A new formal output is required")
    checkpoint=pinned(training/"latest.pt",plan["original_training"]["checkpoint26_sha256"])
    pinned(training/"base.pt",plan["original_training"]["known_base_sha256"])
    train=pinned(args.sources/"train.py",launch["source_sha256"])
    import torch

    state=torch.load(checkpoint,weights_only=True,map_location="cpu")
    if (state["step"],state["epoch"],state["batch"],state["scheduler"]["T_max"],state["scheduler"]["last_epoch"])!=(26,0,26,11112,26):
        raise ValueError("Formal training input is not the independently qualified native CP26")
    for name, pin in state["config"]["sources"].items():
        pinned(args.sources/name,pin)
    with (args.output/"resume-device.json").open("x",encoding="utf-8") as f:
        print(json.dumps({**devices,"starting_update":26,"target_update":target,"plan_sha256":args.plan_sha256}),file=f)
    argv=[sys.executable,"-B","-m","torch.distributed.run","--rdzv-backend=static","--master-addr=127.0.0.1",
          "--master-port=40943","--nnodes=1","--nproc-per-node=4",str(train),"--release",str(args.release),
          "--out",str(training),"--epochs","24","--global-batch","32","--expected-devices","4","--seed","61204",
          "--learning-rate","0.0003","--workers","0","--resume"]
    if target!=11112:
        argv.extend(("--pause-after",str(target)))
    os.execv(argv[0],argv)


if __name__=="__main__":
    main()
