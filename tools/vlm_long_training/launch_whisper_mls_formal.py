"""Bind a matched formal Portuguese plan to fresh, independent approvals."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from audio_release_preflight import checksum, pinned, under
from launch_whisper_mls_train import compile_launch
from launch_whisper_mls_train_static import apply_static_rendezvous


ARMS = {"token-mean":2400,"utterance-mean":2400}


def materialize(candidate, candidate_sha, data, data_sha, execution, execution_sha, now):
    if candidate["authorized_arms"]!={arm:0 for arm in ARMS} or candidate["horizon"]!=2400:
        raise ValueError("Expected the frozen pre-authorization 2,400-step pair proposal")
    dose=data["dose"]
    frozen=data["frozen_training"]
    if (data["decision"]!="authorized_for_requested_dose" or data["formal_training_authorized"] is not True
            or data["authorized_arms"]!=ARMS or dose["devices"]!=8 or dose["effective_batch"]!=16
            or dose["waveform_presentations_per_arm"]!=38400 or dose["total_waveform_presentations"]!=76800
            or frozen["receipt_sha256"]!=candidate["release_sha256"]
            or frozen["manifest_sha256"]!=candidate["train_manifest_sha256"]
            or frozen["ordered_waveforms_sha256"]!=candidate["ordered_waveforms_sha256"]
            or frozen["dose_receipt_sha256"]!=candidate["dose_receipt_sha256"]):
        raise ValueError("The data-use decision must authorize both exact 38,400-exposure arms")
    if (execution["decision"]!="approved_matched2400_sequential_same_eight_dcus"
            or execution["candidate_sha256"]!=candidate_sha
            or execution["dataset_use_sha256"]!=data_sha
            or execution["node"]!=candidate["node"] or execution["parent"]!=candidate["parent"]
            or execution["launches"]!=list(ARMS) or execution["max_minutes_per_arm"]!=candidate["launch"]["minutes"]
            or execution["numeric_rendezvous"]!="127.0.0.1:39431"
            or now>=datetime.fromisoformat(execution["valid_until"])):
        raise ValueError("The exact one-node sequential execution approval is required")
    return {**candidate,"authorized_arms":ARMS,"formal_data_use_sha256":data_sha,
            "formal_execution_approval_sha256":execution_sha,"frozen_candidate_sha256":candidate_sha}


def load(project,path,pin):
    return json.loads(pinned(under(project,path),pin).read_bytes())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("authorize","argv"))
    p.add_argument("project",type=Path)
    p.add_argument("staging",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("data_use",type=Path)
    p.add_argument("execution_approval",type=Path)
    p.add_argument("runtime_plan",type=Path)
    for name in ("candidate","data-use","execution-approval"):
        p.add_argument(f"--{name}-sha256",required=True)
    p.add_argument("--arm",choices=tuple(ARMS))
    args=p.parse_args()
    project=args.project.resolve(strict=True)
    source=under(project,args.staging)
    runtime=under(project,args.runtime_plan.parent)/args.runtime_plan.name
    plan=materialize(load(project,args.candidate,args.candidate_sha256),args.candidate_sha256,
                     load(project,args.data_use,args.data_use_sha256),args.data_use_sha256,
                     load(project,args.execution_approval,args.execution_approval_sha256),args.execution_approval_sha256,
                     datetime.now(timezone.utc))
    raw=(json.dumps(plan,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n").encode()
    if args.action=="authorize":
        if args.arm is not None:
            p.error("Authorization operates on the full matched pair")
        with runtime.open("xb") as out:
            out.write(raw)
        print(json.dumps({"runtime_plan_sha256":sha256(raw).hexdigest(),"authorized_arms":ARMS}))
        return
    if args.arm is None or runtime.read_bytes()!=raw:
        p.error("Bind an exact previously authorized runtime plan and one arm")
    print(json.dumps(apply_static_rendezvous(compile_launch(project,source,runtime,checksum(runtime),args.arm,2400),39431)))


if __name__=="__main__":
    main()
