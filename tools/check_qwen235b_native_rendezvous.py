"""Record the first native store/helper/collective boundary on two known Qwen hosts."""

from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import socket
from time import monotonic

HOSTS=("f13r4n14","f13r4n15")
DATA_HELPER="megatron/core/datasets/helpers_cpp.cpython-310-x86_64-linux-gnu.so"
SHA="1a09c475d7698a466aaa006dcdd8cbb30f139f5334ea8018a3d050a2d9dd08bf"


def run(output, provider, mode, parent):
    rank, local, world=(int(os.environ[key]) for key in ("RANK","LOCAL_RANK","WORLD_SIZE"))
    per_node=8 if mode=="gloo" else 1
    backend="gloo" if mode=="gloo" else "nccl"
    node=socket.gethostname().split(".")[0]
    step=parent+"."+os.environ["SLURM_STEP_ID"]
    if (world!=2*per_node or local not in range(per_node) or node not in HOSTS or os.environ["SLURM_JOB_ID"]!=parent):
        raise ValueError("The actual startup rank layout is not the admitted two-host plan")
    start=monotonic()
    def record(phase,**kwargs):
        body={"rank":rank,"local_rank":local,"node":node,"world":world,"step":step,"phase":phase,
              "elapsed_s":monotonic()-start,"utc":datetime.now(timezone.utc).isoformat(),**kwargs}
        with (output/f"rank-{rank:02d}-{phase}.json").open("x") as f:
            json.dump(body,f,sort_keys=True,allow_nan=False)
            f.write("\n")
    record("entered",backend=backend)
    import torch
    import torch.distributed as dist

    if torch.version.hip!="6.3.26113":
        raise ValueError("The portable probe must use the exact original DTK")
    if mode=="gloo":
        if any(os.environ.get(k)!="" for k in ("HIP_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES")) or torch.cuda.device_count()!=0:
            raise ValueError("The CPU control must expose zero devices")
        device=torch.device("cpu")
    else:
        if torch.cuda.device_count()!=1 or local!=0:
            raise ValueError("The independent GPU arm admits exactly one local device per host")
        torch.cuda.set_device(0)
        device=torch.device("cuda",0)
    record("torch_ready",torch=torch.__version__,hip=torch.version.hip,gpu=int(mode=="rccl"))
    dist.init_process_group(backend=backend,timeout=timedelta(seconds=100))
    record("process_group_ready",actual_backend=str(dist.get_backend()))
    store=dist.distributed_c10d._get_default_store()
    if rank==0:
        record("helper_enter")
        from megatron.core.datasets import utils
        helper=provider/DATA_HELPER
        old_mtime=helper.stat().st_mtime_ns
        if sha256(helper.read_bytes()).hexdigest()!=SHA:
            raise ValueError("The expected original .4471 helper is absent")
        utils.compile_helpers()
        native=import_module("megatron.core.datasets.helpers_cpp")
        if Path(native.__file__).resolve(strict=True)!=helper or old_mtime!=helper.stat().st_mtime_ns:
            raise ValueError("The original helper import/rebuild discipline changed")
        record("helper_return",helper_sha256=SHA)
        store.set("qwen235b-original-helper-ready",SHA)
    if store.get("qwen235b-original-helper-ready")!=SHA.encode():
        raise RuntimeError("The actual default-group store did not convey the rank-zero helper pin")
    record("c10d_helper_key_verified")
    dist.barrier()
    record("first_default_barrier_pass")
    value=torch.tensor(rank+1,device=device,dtype=torch.int64)
    dist.all_reduce(value)
    if value.item()!=world*(world+1)//2:
        raise ValueError("The actual default all-reduce omitted peers")
    dist.destroy_process_group()
    record("complete",sum_rank_values=value.item(),expected=world*(world+1)//2,
           qwen_weight_payload_bytes=0,optimizer_updates=0)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--provider",type=Path,required=True)
    p.add_argument("--mode",choices=("gloo","rccl"),required=True)
    p.add_argument("--parent",required=True)
    a=p.parse_args()
    run(a.output,a.provider,a.mode,a.parent)
