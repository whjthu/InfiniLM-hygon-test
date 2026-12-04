"""Run an approved four-DCU FSD50K qualification and resume its original CP25."""

from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
import fcntl
from hashlib import file_digest
import json
from math import isfinite
import os
from pathlib import Path
import runpy
import shlex
import subprocess
from time import monotonic, sleep


PHASES = {"fresh25": 25, "resume26": 1}
RUNTIME_PIN = "952ff1edb09a284cd43582007443c142c36c12917e18a4ac8753a6369171ef11"
CHECKPOINT_READER = r"""
from hashlib import sha256
import json,math,sys
from pathlib import Path
import torch

path,base=map(Path,sys.argv[1:3])
step=int(sys.argv[3])
if torch.cuda.device_count():
    raise ValueError("Checkpoint verification must expose no DCUs")
state=torch.load(path,map_location="cpu",weights_only=True)
if (state["step"],state["epoch"],state["batch"])!=(step,0,step):
    raise ValueError("Unexpected optimizer or data cursor")
with base.open("rb") as source:
    base_pin=sha256(source.read()).hexdigest()
if state["base_sha256"]!=base_pin:
    raise ValueError("Checkpoint base identity differs")
sched=state["scheduler"]
optim=state["optimizer"]
expected=1e-5+(3e-4-1e-5)*(1+math.cos(math.pi*step/11112))/2
if (sched["last_epoch"]!=step or sched["T_max"]!=11112
        or not math.isclose(optim["param_groups"][0]["lr"],expected,rel_tol=1e-10)):
    raise ValueError("The saved cosine phase and AdamW learning rate differ")
parameters=state["model"]
slots=optim["state"]
if not slots or len(slots)!=len(parameters):
    raise ValueError("AdamW state does not cover the trainable model")
if not all(torch.isfinite(value).all().item() for value in parameters.values()):
    raise ValueError("A deserialized model tensor is nonfinite")
for slot in slots.values():
    if int(slot["step"])!=step or any(not torch.isfinite(slot[k]).all().item() for k in ("exp_avg","exp_avg_sq")):
        raise ValueError("A deserialized AdamW slot differs")
print(json.dumps(dict(step=step,epoch=0,batch=step,parameters=sum(v.numel() for v in parameters.values()),
                      model_tensors=len(parameters),optimizer_slots=len(slots),lr=expected,
                      base_sha256=base_pin,independent_cpu_readback=True,saved_rng_state=False)))
"""


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_pinned(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected frozen file: {path.name}")
    return json.loads(path.read_bytes())


def within_approval(plan, plan_pin, data, data_pin, preflight, preflight_pin, approval, now):
    seconds = (now - datetime.fromisoformat(preflight["observed_at"])).total_seconds()
    if (data["decision"] != "approved_fsd50k_25_plus_1_only"
            or data["execution_plan_sha256"] != plan_pin or data["authorized_phases"] != PHASES
            or data["actual_total_waveform_presentations"] != 832):
        raise ValueError("The frozen training data consent must cover exactly 832 presentations")
    if (preflight["plan_sha256"] != plan_pin or preflight["data_authority_sha256"] != data_pin
            or preflight["physical"]["node"] != plan["node"] or preflight["physical"]["numeric_port"] != plan["port"]
            or len(set(preflight["physical"]["pcis"])) != 8 or preflight["output_filesystem"] not in {"nfs", "nfs4", "afs"}
            or seconds < 0):
        raise ValueError("The signed preflight must bind the node, project filesystem and authorized data")
    if (approval["decision"] != "approved_fsd50k_native_25_plus_1_execution"
            or approval["plan_sha256"] != plan_pin or approval["data_use_sha256"] != data_pin
            or approval["preflight_sha256"] != preflight_pin or approval["parent"] != plan["parent"]
            or approval["node"] != plan["node"] or approval["cards"] != 4 or approval["launches"] != list(PHASES)
            or approval["max_minutes_per_phase"] != plan["max_minutes_per_phase"]
            or approval["numeric_rendezvous"] != f"127.0.0.1:{plan['port']}"
            or now >= datetime.fromisoformat(approval["valid_until"])):
        raise ValueError("The exact independent execution authorization is required")


def compile_argv(project, stage, plan, phase, runtime, authority, plan_pin, data_pin, checkpoint=None):
    control = Path(plan["control_output"])
    release = project / plan["release"]
    sources = project / plan["shared_source"]
    script = stage / Path(plan["worker"]).name
    run_home = control / ("cache-" + phase)
    exposed = [stage, sources, authority, *(release / item for item in ("receipt.json","train.jsonl",
                                                                        "dev.jsonl","train","dev"))]
    binds = [f"{path}:{path}:ro" for path in exposed]
    binds.extend(f"{source}:{target}:ro" for source, target in runtime["bind_ro"].items())
    binds.extend((f"{control}:{control}:rw","/usr/local/hyhal:/opt/hyhal:ro"))
    shell_args = ["env","OMP_NUM_THREADS=1","PYTHONNOUSERSITE=1","HF_HUB_OFFLINE=1",
                  f"HOME={run_home}",f"XDG_CONFIG_HOME={run_home}",f"MIOPEN_USER_DB_PATH={run_home}/miopen-db",
                  f"MIOPEN_CUSTOM_CACHE_DIR={run_home}/miopen-cache","PYTHONPATH="+":".join(runtime["pythonpath"][:2]),
                  "/usr/bin/python3","-B",str(script),str(stage/"plan.json"),str(authority),str(sources),str(release),
                  str(control),"--plan-sha",plan_pin,"--authorization-sha",data_pin,"--phase",phase]
    if checkpoint is not None:
        shell_args += ["--checkpoint25-sha",checkpoint]
    hidden = ("test", "test.jsonl","gold.private.jsonl","assets.private.jsonl")
    shell = "set -e; " + "; ".join("test ! -e "+shlex.quote(str(release/item)) for item in hidden)
    shell += "; source /opt/dtk/env.sh; exec " + shlex.join(shell_args)
    label = next(position["label"] for position in plan["phases"] if position["id"]==phase)
    argv = ["srun",f"--jobid={plan['parent']}",f"--job-name={label}",f"--nodelist={plan['node']}",
            "--nodes=1","--ntasks=1","--gres=dcu:4","--exact",f"--mem={plan['shared_memory_mib']}M",
            f"--time={plan['max_minutes_per_phase']}","--immediate=20","--kill-on-bad-exit=1",
            runtime["apptainer"],"exec","--rocm","--no-home","--no-mount","hostfs,cwd,bind-paths",
            "--bind",",".join(binds),runtime["container"],"/bin/bash","-c",shell]
    return argv, label


def measured_steps(stdout, steps):
    seen = {step: {} for step in steps}
    hardware = {}
    decoder = json.JSONDecoder()
    for line in stdout.read_text(encoding="utf-8",errors="replace").splitlines():
        pending=line.lstrip()
        if not pending.startswith("{"):
            continue
        while pending:
            row, end=decoder.raw_decode(pending)
            pending=pending[end:].lstrip()
            if "device" in row:
                if row["rank"] in hardware:
                    raise ValueError("Duplicate native hardware rank")
                hardware[row["rank"]] = row
            if "train_loss" in row and row["step"] in seen:
                bucket = seen[row["step"]]
                if (row["rank"] in bucket or row["global_batch"] != 32 or row["gradient_norm"] <= 0
                        or not all(isfinite(row[key]) for key in ("train_loss","gradient_norm","seconds_per_step_window"))):
                    raise ValueError("Invalid native training telemetry")
                bucket[row["rank"]] = row
    if any(set(rows) != set(range(4)) for rows in seen.values()) or set(hardware)!=set(range(4)):
        raise ValueError("Missing native training rows or missing initial DCU identity")
    return {"steps":seen,"hardware":hardware}


def read_checkpoint(helpers, plan, runtime, control, model_out, checkpoint, step):
    label=f"fsd50k-residual96-cp{step}-zero-readback-v1"
    if helpers["native"](plan["parent"],label) or helpers["observe"](plan["parent"],label):
        raise ValueError("Original independent checkpoint readback already exists")
    binds=[f"{control}:{control}:ro","/usr/local/hyhal:/opt/hyhal:ro"]
    binds.extend(f"{source}:{target}:ro" for source,target in runtime["bind_ro"].items())
    command=["env","CUDA_VISIBLE_DEVICES=","HIP_VISIBLE_DEVICES=","ROCR_VISIBLE_DEVICES=","OMP_NUM_THREADS=1",
             "PYTHONNOUSERSITE=1","PYTHONPATH="+":".join(runtime["pythonpath"][:2]),"/usr/bin/python3","-B",
             "-c",CHECKPOINT_READER,str(checkpoint),str(model_out/"base.pt"),str(step)]
    argv=["srun",f"--jobid={plan['parent']}",f"--job-name={label}",f"--nodelist={plan['node']}",
          "--nodes=1","--ntasks=1","--exact","--gres=none","--mem=8192M","--time=00:03:00","--immediate=5",
          runtime["apptainer"],"exec","--rocm","--no-home","--no-mount","hostfs,cwd,bind-paths","--bind",
          ",".join(binds),runtime["container"],"/bin/bash","-c","set -e; source /opt/dtk/env.sh; exec "+shlex.join(command)]
    helpers["write"](control/f"checkpoint-{step}-reader-launch.json",{"argv":argv,"checkpoint_sha256":digest(checkpoint)})
    with (control/f"checkpoint-{step}-reader.stdout").open("xb") as out,(control/f"checkpoint-{step}-reader.stderr").open("xb") as err:
        subprocess.run(argv,stdout=out,stderr=err,timeout=190,check=True)
    data=json.loads((control/f"checkpoint-{step}-reader.stdout").read_text().splitlines()[-1])
    deadline=monotonic()+30
    while monotonic()<deadline:
        rows=helpers["native"](plan["parent"],label)
        if len(rows)==1 and rows[0][2:4]==["COMPLETED","0:0"] and "gres/dcu" not in rows[0][6]:
            return dict(data,native=rows[0])
        sleep(2)
    raise ValueError("Independent checkpoint deserialization lacks native C0 accounting")


def consume_terminal(helper, plan, runtime, control, phase, row, checkpoint):
    device=json.loads((control/(phase+"-device.json")).read_bytes())
    if device["step"]!=row[0] or device["node"]!=plan["node"]:
        raise ValueError("Checkpoint run identity differs from the original accounting")
    measurements=(1,25) if phase=="fresh25" else (26,)
    telemetry=measured_steps(control/(phase+"-stdout.log"),measurements)
    model_out=Path(plan["training_output"])
    latest=model_out/"latest.pt"
    if phase=="fresh25":
        archive=control/"checkpoint-25.pt"
        os.link(latest,archive)
        checkpoint=digest(archive)
        if digest(latest)!=checkpoint:
            raise ValueError("Immutable CP25 archive differs")
        readback=read_checkpoint(helper,plan,runtime,control,model_out,archive,25)
    else:
        readback=read_checkpoint(helper,plan,runtime,control,model_out,latest,26)
    if not latest.stat().st_size:
        raise ValueError("A portable optimizer state must exist")
    evidence={"native_step":row[0],"telemetry":telemetry,"checkpoint_sha256":digest(latest),
              "optimizer_updates":PHASES[phase],"device":device,"independent_checkpoint_readback":readback}
    return evidence,checkpoint


def run(project, stage, data_path, preflight_path, approval_path, helpers_path, bindings,
        original_terminal_pin=None, original_controller_failure_pin=None):
    plan_pin, data_pin, preflight_pin, approval_pin = bindings
    plan = read_pinned(stage/"plan.json",plan_pin)
    data = read_pinned(data_path,data_pin)
    preflight = read_pinned(preflight_path,preflight_pin)
    approval = read_pinned(approval_path,approval_pin)
    within_approval(plan,plan_pin,data,data_pin,preflight,preflight_pin,approval,datetime.now(timezone.utc))
    runtime = read_pinned(project/"results/gemma-vizwiz6000-base-lrhalf-64-v1/runtime.json",RUNTIME_PIN)
    if digest(stage/Path(plan["worker"]).name)!=plan["worker_sha256"]:
        raise ValueError("Changed container worker")
    helper = runpy.run_path(str(helpers_path))
    write,native,observe,admit=(helper[key] for key in ("write","native","observe","admit"))
    control=Path(plan["control_output"])
    recovering=original_terminal_pin is not None or original_controller_failure_pin is not None
    outcome=control/("reconciled-result.json" if recovering else "control-result.json")
    if not recovering:
        control.mkdir(mode=0o700)
    elif not original_terminal_pin or not original_controller_failure_pin or outcome.exists():
        raise ValueError("Recovery requires both original immutable receipts and one fresh continuation")
    checkpoint=None
    phases={}
    try:
        if recovering:
            old=read_pinned(control/"control-result.json",original_controller_failure_pin)
            original=read_pinned(control/"fresh25-native-terminal.json",original_terminal_pin)
            label=plan["phases"][0]["label"]
            row,=native(plan["parent"],label)
            resume_label=plan["phases"][1]["label"]
            if (old["state"]!="FAILED_OR_UNRECONCILED" or old["completed"] or old["error_type"]!="JSONDecodeError"
                    or not old["reason"].startswith("Extra data:")
                    or original["step"]!=row[0] or original["state"]!="COMPLETED" or original["exit_code"]!="0:0"
                    or original["subprocess_rc"] or row[2:4]!=["COMPLETED","0:0"] or "gres/dcu=4" not in row[6]
                    or native(plan["parent"],resume_label) or observe(plan["parent"],resume_label)
                    or (control/"checkpoint-25.pt").exists()):
                raise ValueError("Only the known post-run telemetry parse failure may continue after original CP25")
            phases["fresh25"],checkpoint=consume_terminal(helper,plan,runtime,control,"fresh25",row,checkpoint)
            write(control/"fresh25-reconciled-result.json",dict(phases["fresh25"],config_sha256=plan_pin,
                  prior_controller_failure_sha256=original_controller_failure_pin))
        arm_sequence=("resume26",) if recovering else PHASES
        for phase in arm_sequence:
            arm_home=control/("cache-"+phase)
            arm_home.mkdir(mode=0o700)
            for name in ("miopen-db","miopen-cache"):
                (arm_home/name).mkdir(mode=0o700)
            argv,label=compile_argv(project,stage,plan,phase,runtime,data_path,plan_pin,data_pin,checkpoint)
            with (project/"control/training-submission-queue/.publisher-lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                now=datetime.now(timezone.utc)
                within_approval(plan,plan_pin,data,data_pin,preflight,preflight_pin,approval,now)
                fresh=admit(plan["parent"],plan["node"],label,approval,control,
                            json.loads((stage/"holds.json").read_bytes()),plan["port"])
                if [card[0] for card in fresh["cards"]]!=preflight["physical"]["pcis"]:
                    raise ValueError("Placement changed from the original review")
                write(control/(phase+"-launch.json"),{"argv":argv,"physical":fresh,"approval_sha256":approval_pin})
                with (control/(phase+"-stdout.log")).open("xb") as out,(control/(phase+"-stderr.log")).open("xb") as err:
                    process=subprocess.Popen(argv,stdout=out,stderr=err,start_new_session=True)
                deadline=monotonic()+20
                while monotonic()<deadline:
                    rows=observe(plan["parent"],label)
                    if rows:
                        row,=rows
                        if row["NodeList"]!=plan["node"] or "gres/dcu=4" not in row["TRES"]:
                            raise ValueError("Native allocation differs from the signed scope")
                        write(control/(phase+"-first-native.json"),row)
                        break
                    if process.poll() is not None:
                        break
                    sleep(.5)
            rc=process.wait(timeout=plan["max_minutes_per_phase"]*60+90)
            deadline=monotonic()+60
            while monotonic()<deadline:
                rows=native(plan["parent"],label)
                if len(rows)==1 and rows[0][2] not in {"PENDING","RUNNING","CONFIGURING","COMPLETING"}:
                    break
                sleep(2)
            else:
                raise ValueError("Original native outcome remains unknown")
            row,=rows
            write(control/(phase+"-native-terminal.json"),{"step":row[0],"state":row[2],"exit_code":row[3],
                                                         "elapsed":row[4],"subprocess_rc":rc})
            if rc or row[2:4]!=["COMPLETED","0:0"] or "gres/dcu=4" not in row[6]:
                raise ValueError("Original four-DCU training step failed")
            phases[phase],checkpoint=consume_terminal(helper,plan,runtime,control,phase,row,checkpoint)
            phases[phase]["config_sha256"]=plan_pin
            write(control/(phase+"-result.json"),phases[phase])
        write(outcome,{"state":"NATIVE_25_PLUS_1_COMPLETE","phases":phases,"resumed_from_original_cp25":recovering,
                       "actual_total_waveform_presentations":832,"formal_training":False})
    except Exception as error:
        write(outcome,{"state":"FAILED_OR_UNRECONCILED","completed":list(phases),
                       "error_type":type(error).__name__,"reason":str(error)})
        raise


def main():
    parser=ArgumentParser(description=__doc__)
    for argument in ("project","stage","data_use","preflight","execution_approval","helpers"):
        parser.add_argument(argument,type=Path,metavar=argument.replace("_","-"))
    for argument in ("plan","data-use","preflight","execution-approval"):
        parser.add_argument(f"--{argument}-sha256",required=True)
    parser.add_argument("--original-fresh25-terminal-sha256")
    parser.add_argument("--original-controller-failure-sha256")
    args=parser.parse_args()
    run(args.project,args.stage,args.data_use,args.preflight,args.execution_approval,args.helpers,
        (args.plan_sha256,args.data_use_sha256,args.preflight_sha256,args.execution_approval_sha256),
        args.original_fresh25_terminal_sha256,args.original_controller_failure_sha256)


if __name__=="__main__":
    main()
