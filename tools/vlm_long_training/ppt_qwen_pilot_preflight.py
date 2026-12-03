"""Freeze a bounded PPT corpus and exercise the actual JPEG input of Qwen Swift."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys

from ppt_editable import SPLITS, canonical, generate, records
from ppt_native_driver import APPTAINER, BASE, FONT, FONT_SHA, STAGE, write
from ppt_native_preflight import encode
from ppt_qwen_view import adapt, digest


def main():
    ap = ArgumentParser(description=__doc__)
    modes = ap.add_subparsers(dest="mode",required=True)
    host = modes.add_parser("prepare")
    host.add_argument("project",type=Path)
    host.add_argument("result",type=Path)
    host.add_argument("--parent",required=True)
    host.add_argument("--node",required=True)
    native = modes.add_parser("encode")
    for name in ("model","bound","public"):
        native.add_argument(name,type=Path)
    a = ap.parse_args()
    if a.mode == "encode":
        panels = {s:records(a.bound/"data"/f"{s}.jsonl")[:2] for s in ("train","dev")}
        panels["test"] = records(a.public/"test.jsonl")[:2]
        observed, versions = encode(a.model,panels)
        print(canonical(dict(encoded=observed,versions=versions)).decode().strip(),flush=True)
        return
    root = a.project.resolve(strict=True)
    result = a.result
    stage = root/STAGE
    if (not result.resolve().is_relative_to(root) or os.environ.get("SLURM_JOB_ID")!=a.parent
            or socket.gethostname().split(".")[0]!=a.node or digest(FONT)!=FONT_SHA):
        raise ValueError("Zero-card engineering pilot project, parent, node, or font differs")
    native_step = os.environ.get("SLURM_STEP_ID","")
    if not native_step.isdecimal():
        raise ValueError("Expected a numbered CPU step")
    result.mkdir(mode=0o700)
    sys.path.insert(0,str(stage/"python-deps"))
    public, gold, view = tuple(result/s for s in ("public","private","native-jpeg"))
    plan = dict(seed=761306,width=1280,height=720,families={"train":32,"dev":8,"test":8},
                slides={"train":256,"dev":64,"test":64})
    manifest = generate(plan,public,gold,FONT)
    pins = {name:manifest["public_files"][name] for name in ("train.jsonl","dev.jsonl","images.jsonl")}
    adapter = adapt(public,view,pins=pins,train_limit=256,dev_limit=64)
    model = root/BASE
    runtime = root/"results/training-vlm-swift-offline-runtime-v1"
    processor = root/"results/training-minicpm-hygon-processor-r2/cpu/runtime-site"
    vision = root/"results/training-qwen-vision014-CPU-v2/vision"
    code = Path(__file__).resolve().parent
    dep = stage/"python-deps"
    binds = [f"{p}:{p}:ro" for p in (code,dep,view,public,model)]
    binds.extend((f"{runtime}:/swift-runtime:ro",f"{processor}:/processor:ro",f"{vision}:/vision:ro"))
    environ = dict(PYTHONPATH=f"/vision:/processor:/swift-runtime/site:{dep}:{code}", HF_HUB_OFFLINE=1,
                   TRANSFORMERS_OFFLINE=1,PYTHONNOUSERSITE=1,OMP_NUM_THREADS=1,
                   HIP_VISIBLE_DEVICES="",CUDA_VISIBLE_DEVICES="",ROCR_VISIBLE_DEVICES="")
    inner = ["/usr/bin/python3","-B",str(Path(__file__).resolve()),"encode",str(model),str(view),str(public)]
    body = "set -e; source /opt/dtk/env.sh; exec "+shlex.join(
        ["env",*(f"{k}={v}" for k,v in environ.items()),*inner])
    command = [APPTAINER,"exec","--no-home","--bind",",".join(binds),str(root/"containers/dtk26-sandbox-r1"),
               "/bin/bash","-c",body]
    proc = subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=180)
    if proc.returncode:
        raise ValueError("Native JPEG encoding failed: "+" ".join(proc.stderr.splitlines()[-5:]))
    native_summary = json.loads(proc.stdout.splitlines()[-1])
    if any(Path(row["images"][0]).suffix!=".jpg" for split in ("train","dev")
           for row in records(view/"data"/f"{split}.jsonl")):
        raise ValueError("Actual trainer input is not JPEG")
    report = dict(slurm=a.parent+"."+native_step,counts=manifest["counts"],gpus=0,model_updates=0,
                  data_contract_path=str(view/"dataset-contract.json"),data_manifest_sha256=adapter["data_manifest_sha256"],
                  data_contract_sha256=digest(view/"dataset-contract.json"), blind_manifest_sha256=digest(public/"test.jsonl"),
                  stage_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),**native_summary)
    write(result/"result.json",report)
    print(canonical(report).decode().strip(),flush=True)


if __name__=="__main__":
    main()
