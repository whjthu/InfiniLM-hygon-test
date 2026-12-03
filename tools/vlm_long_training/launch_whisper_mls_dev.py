"""Construct the isolated native baseline and run its zero-DCU mount preflight."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shlex
import subprocess

from audio_release_preflight import pinned, under


def command(project, plan, preflight_dir=None):
    rt=json.loads(pinned(under(project,plan["runtime"]["config"]),plan["runtime"]["config_sha256"]).read_bytes())
    root=under(project,plan["sources"]["staged_directory"])
    for name,pin in plan["sources"].items():
        if name!="staged_directory":
            if Path(name).name!=name:
                raise ValueError("Prediction source members must be plain filenames")
            pinned(root/name,pin)
    basis=plan["basis"]
    view=under(project,basis["view"])
    pinned(view,basis["view_sha256"])
    model=Path(plan["model"]["root"]).resolve(strict=True)
    binding=under(project,plan["model"]["binding"])
    pinned(binding,plan["model"]["binding_sha256"])
    release=under(project,basis["release"])
    media=under(project,basis["media"])
    resources=plan["resources"]
    src_model="{source}:{source}:ro"
    bind=[src_model.format(source=src) for src in (root,model,media,binding)]
    bind.extend(f"{src}:{dst}:ro" for src,dst in rt["bind_ro"].items())
    bind.append("/usr/local/hyhal:/opt/hyhal:ro")
    gpu_out=project/plan["output"]
    cache=(gpu_out if preflight_dir is None else preflight_dir)/"cache"
    out=cache.parent
    bind.append(f"{out}:{out}:rw")
    no_paths=[str(release/path) for path in plan["runtime"]["required_unreadable_in_prediction_container"]]
    hidden_guard="; ".join("test ! -e "+shlex.quote(path) for path in no_paths)
    env=["env","HF_HUB_OFFLINE=1","TRANSFORMERS_OFFLINE=1","PYTHONNOUSERSITE=1","OMP_NUM_THREADS=1",
         "PYTHONPATH="+":".join(rt["pythonpath"][:2]),f"HOME={cache}",f"XDG_CONFIG_HOME={cache}",
         f"MIOPEN_USER_DB_PATH={cache}/miopen-db",f"MIOPEN_CUSTOM_CACHE_DIR={cache}/miopen-cache"]
    gpu=preflight_dir is None
    if gpu:
        payload=plan["prediction_argv"]
    else:
        env.extend(["CUDA_VISIBLE_DEVICES=","HIP_VISIBLE_DEVICES=","ROCR_VISIBLE_DEVICES="])
        probe=(
            "from pathlib import Path; import torch,sys; from transformers import WhisperForConditionalGeneration; "
            "sys.path.insert(0,str(Path(sys.argv[1]).parent)); "
            "from whisper_mls_portuguese_dev import read_view; from whisper_mls_portuguese import pcm_bytes; "
            "planned=read_view(Path(sys.argv[1]),sys.argv[2]); item=next(iter(planned.values())); "
            "assert torch.cuda.device_count()==0; "
            "pcm,decoder=pcm_bytes(Path(sys.argv[3]),item); "
            "from transformers import WhisperProcessor; from whisper_mls_portuguese import configure_prefix; "
            "processor=WhisperProcessor.from_pretrained(sys.argv[4],local_files_only=True); "
            "print('PRECHECK',len(planned),len(pcm),decoder,configure_prefix(processor),torch.version.hip)"
        )
        payload=["/usr/bin/python3","-B","-c",probe,str(view),basis["view_sha256"],str(project),str(model)]
    return [
        "srun","--jobid="+resources["parent"],
        "--job-name="+plan["label"]+("" if gpu else "-mount-preflight"),
        "--nodes=1","--ntasks=1","--nodelist="+resources["candidate_node"],"--exact",
        "--gres="+("dcu:1" if gpu else "none"),
        "--mem="+str(resources["memory_mib"] if gpu else 8192)+"M",
        "--time="+str(resources["time_minutes"] if gpu else 5),
        "--immediate=10","--kill-on-bad-exit=1",rt["apptainer"],"exec","--rocm","--no-home",
        "--no-mount","hostfs,cwd,bind-paths","--bind",",".join(bind),rt["container"],"/bin/bash","-c",
        "set -e; "+hidden_guard+"; source /opt/dtk/env.sh; exec "+shlex.join([*env,*payload]),
    ]


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("plan",type=Path)
    p.add_argument("--plan-sha",required=True)
    p.add_argument("--preflight-dir",type=Path)
    args=p.parse_args()
    project=args.project.resolve(strict=True)
    plan=json.loads(pinned(args.plan,args.plan_sha).read_bytes())
    if args.preflight_dir is None:
        print(json.dumps(command(project,plan)))
        return
    parent=under(project,args.preflight_dir.parent)
    preflight_dir=parent/args.preflight_dir.name
    argv=command(project,plan,preflight_dir)
    preflight_dir.mkdir(mode=0o700)
    cache=preflight_dir/"cache"
    cache.mkdir(mode=0o700)
    with (preflight_dir/"native.log").open("xb") as out, (preflight_dir/"native.err").open("xb") as err:
        run=subprocess.run(argv,stdout=out,stderr=err,timeout=320)
    print(json.dumps({"returncode":run.returncode,"request_kind":"zero-DCU mount preflight","output":str(preflight_dir)}))
    raise SystemExit(run.returncode)


if __name__=="__main__":
    main()
