"""Train the original SDXL VAE from its configuration and independent CC0 images."""

from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory

from data import admit, digest, identity, write
from worker import check_ranks, device_pci, pixels


PIPE = "results/sdxl-official-pipeline18-verify-77973a00e2004b8cb79c38cce05b6eb9/pipeline"
VAE_CONFIG_SHA = "0b331c8ac22ded5f9997a144a575c1d113d6169aff262c353f39015bd24a6264"
DATA = "incoming/sdxl-cc0-silhouette-caption-mse-ddp-f13r2n07-v1/data"
DATA_SHA = "9abb88e1fda745724ea7d08a92058a666cfe9fb6d29c02595750c3f531227b89"
RUNTIME = "results/training-t06-sdxl-runtime-v1"
DIFFUSERS_SHA = "27b79203d8e25aa693aefceed1a03838b51cfe6359317e16cb50e941a79e2ac9"
APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
SEED, RESOLUTION, BETA = 20261204, 512, 1e-6


def shared(path):
    fs = subprocess.check_output(["findmnt","-n","-o","FSTYPE","-T",str(path)], text=True, timeout=8).strip()
    if fs not in {"afs", "openafs", "nfs", "nfs4"}:
        raise ValueError(f"Use shared storage for {path}")


def prepare(project, target):
    if not target.is_relative_to(project) or target.exists() or target.is_symlink():
        raise ValueError("Specify a new scratch bundle in the project")
    source, data = project / PIPE / "vae/config.json", project / DATA
    for path in (source, data, target.parent):
        shared(path)
    if source.is_symlink() or source.stat().st_size != 642 or digest(source) != VAE_CONFIG_SHA:
        raise ValueError("Source differs from the exact original SDXL VAE configuration")
    with TemporaryDirectory(dir=target.parent, prefix=".vae-scratch-") as work:
        stage = Path(work) / "bundle"
        stage.mkdir()
        admitted = admit(data, data/"manifest.jsonl", DATA_SHA, "smoke", stage/"admitted.json")
        if [len(admitted[s]) for s in ("train","dev","test")] != [24,6,0]:
            raise ValueError("Expected 24 independent CC0 training and 6 development photos")
        (stage/"config.json").write_bytes(source.read_bytes())
        write(stage/"plan.json", dict(schema=1, input_sha=digest(stage/"admitted.json"),
              config_sha=VAE_CONFIG_SHA, resolution=RESOLUTION, seed=SEED, beta=BETA))
        stage.rename(target)
    return digest(target/"plan.json")


def validate(bundle, plan_sha):
    if (digest(bundle/"plan.json") != plan_sha or
            {member.name for member in bundle.iterdir()} != {"plan.json","config.json","admitted.json"}):
        raise ValueError("Scratch bundle must contain only the frozen input and VAE configuration")
    plan = json.loads((bundle/"plan.json").read_bytes())
    if (digest(bundle/"config.json") != VAE_CONFIG_SHA or digest(bundle/"admitted.json") != plan["input_sha"]
            or (plan["config_sha"],plan["resolution"],plan["seed"],plan["beta"])
            != (VAE_CONFIG_SHA,RESOLUTION,SEED,BETA)):
        raise ValueError("Scratch configuration or admitted data changed")
    data = json.loads((bundle/"admitted.json").read_bytes())
    if data["manifest_sha256"] != DATA_SHA:
        raise ValueError("Original CC0 release changed")
    return data


def train_order(rows, step, world):
    if world not in (8,16) or len(rows) < world or step < 0:
        raise ValueError("Invalid data-parallel batch or cursor")
    order = sorted(rows, key=lambda row: identity([SEED, row["id"]]))
    return [order[(step*world+slot) % len(order)] for slot in range(world)]


def worker(project, bundle, output, plan_sha, parent, nodes, port, resume):
    data = validate(bundle, plan_sha)
    data_root = data["data_root"]
    if not output.is_relative_to(project) or output.exists() or output.is_symlink():
        raise ValueError("Select a new output in the shared project")
    if not 1024 <= port <= 65535 or len(nodes) not in (1,2) or len(set(nodes)) != len(nodes):
        raise ValueError("Invalid two-update scratch topology")
    shared(output.parent)
    if shutil.disk_usage(output.parent).free < 5_000_000_000:
        raise ValueError("Scratch checkpoint requires 5 GB free in the shared results filesystem")
    if os.environ.get("SLURM_JOB_ID") != parent or not os.environ.get("SLURM_STEP_ID","").isdecimal():
        raise ValueError("Worker must run within the bound Slurm job")
    live = subprocess.check_output(["scontrol","show","hostnames",os.environ["SLURM_STEP_NODELIST"]],
                                   text=True, timeout=8).splitlines()
    if live != nodes:
        raise ValueError("Worker Slurm nodes or rendezvous order changed")
    node_rank = int(os.environ["SLURM_NODEID"])
    if digest(project/RUNTIME/"site/diffusers/__init__.py") != DIFFUSERS_SHA:
        raise ValueError("Diffusers differs from the tested original SDXL provider")
    cache = output.parent / f"{output.name}-cache" / f"node-{node_rank}"
    for name in ("xdg","miopen-db","miopen-kernels","torchinductor","triton","tmp"):
        (cache/name).mkdir(parents=True, exist_ok=True)
    binds = [f"{source}:{source}:ro" for source in (bundle, data_root, Path(__file__).resolve().parent, "/opt/hyhal")]
    binds += [f"{project/RUNTIME}:/training-runtime:ro",f"{output.parent}:{output.parent}:rw"]
    if resume is not None:
        resume = resume.resolve(strict=True)
        if not resume.is_relative_to(project) or resume.is_relative_to(output):
            raise ValueError("Choose a prior scratch checkpoint in the shared project")
        binds.append(f"{resume}:{resume}:ro")
    env = dict(PYTHONPATH="/training-runtime/site", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HOME=cache, XDG_CACHE_HOME=cache/"xdg",
               MIOPEN_USER_DB_PATH=cache/"miopen-db", MIOPEN_CUSTOM_CACHE_DIR=cache/"miopen-kernels",
               TORCHINDUCTOR_CACHE_DIR=cache/"torchinductor", TRITON_CACHE_DIR=cache/"triton", TMPDIR=cache/"tmp",
               OMP_NUM_THREADS=1)
    args = ["/usr/bin/python3","-B","-m","torch.distributed.run","--nnodes",str(len(nodes)),
            "--nproc_per_node","8","--node_rank",str(node_rank),"--master_addr",nodes[0],"--master_port",str(port),
            str(Path(__file__).resolve()),"fit",str(bundle),str(output),"--plan-sha",plan_sha,"--nodes",*nodes]
    if resume:
        args.extend(("--resume",str(resume)))
    body = "set -e; source /opt/dtk/env.sh; exec " + shlex.join(
        ["env",*(f"{key}={value}" for key,value in env.items()),*args])
    os.execv(APPTAINER,[APPTAINER,"exec","--rocm","--no-home","--bind",",".join(binds),
                       str(project/"containers/dtk26-sandbox-r1"),"/bin/bash","-c",body])


def fit(bundle, output, plan_sha, nodes, resume):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from diffusers import AutoencoderKL

    admitted = validate(bundle, plan_sha)
    root = Path(admitted["data_root"])
    local, rank, world = (int(os.environ[name]) for name in ("LOCAL_RANK","RANK","WORLD_SIZE"))
    if not torch.version.hip or torch.cuda.device_count() != 8 or world != 8*len(nodes):
        raise ValueError("Expected the exact HIP data-parallel world")
    torch.cuda.set_device(local)
    device = torch.device("cuda",local)
    dist.init_process_group("nccl")
    try:
        import socket

        roster = [None]*world
        site = dict(rank=rank,local=local,node=socket.gethostname().split(".")[0],pci=device_pci(local))
        dist.all_gather_object(roster, site)
        check_ranks(roster, nodes, world)
        if rank == 0:
            output.mkdir(mode=0o700,exist_ok=False)
            write(output/"topology.json", roster)
        dist.barrier()
        torch.manual_seed(SEED)
        torch.cuda.manual_seed(SEED)
        config = json.loads((bundle/"config.json").read_bytes())
        vae = AutoencoderKL.from_config(config).to(device)
        count = sum(p.numel() for p in vae.parameters() if p.requires_grad)
        if not 80_000_000 < count < 87_000_000 or vae.config.latent_channels != 4:
            raise ValueError("Expected all parameters of original SDXL VAE")

        class Objective(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.vae = model

            def forward(self, image, generator=None):
                posterior = self.vae.encode(image).latent_dist
                latent = posterior.mode() if generator is None else posterior.sample(generator=generator)
                decoded = self.vae.decode(latent).sample
                if decoded.shape != image.shape:
                    raise ValueError("VAE reconstruction shape differs")
                l1 = (decoded.float() - image.float()).abs().mean()
                kl = (0.5*(posterior.mean.float().square() + posterior.logvar.float().exp()
                          - 1 - posterior.logvar.float())).mean()
                return l1, kl

        model = DDP(Objective(vae),device_ids=[local],broadcast_buffers=False)
        optimizer = torch.optim.AdamW(vae.parameters(),lr=1e-4,betas=(0.9,0.95),weight_decay=0.01)
        signature = identity([plan_sha,VAE_CONFIG_SHA,world,SEED,RESOLUTION,BETA,
                              digest(Path(__file__)),torch.__version__])
        names = ["state.pt",*(f"rng-{i:03d}.pt" for i in range(world))]
        step = 0
        if resume:
            witness = json.loads((resume/"manifest.json").read_bytes())
            if (witness["signature"] != signature or witness["global_step"] != 1
                    or set(witness["files"]) != set(names)):
                raise ValueError("Only the identical scratch first-update checkpoint can resume")
            if rank == 0:
                for name in names:
                    if digest(resume/name) != witness["files"][name]:
                        raise ValueError(f"Scratch checkpoint changed: {name}")
            dist.barrier()
            state = torch.load(resume/"state.pt",map_location="cpu",weights_only=True)
            vae.load_state_dict(state["model"],strict=True)
            optimizer.load_state_dict(state["optimizer"])
            rng = torch.load(resume/f"rng-{rank:03d}.pt",map_location="cpu",weights_only=True)
            torch.set_rng_state(rng["cpu"])
            torch.cuda.set_rng_state(rng["hip"])
            step = 1
        for current in range(step,2):
            row = train_order(admitted["train"],current,world)[rank]
            pre = [m.conv_in.weight.detach().clone() for m in (vae.encoder,vae.decoder)]
            batch = pixels(root,row,RESOLUTION,torch)[0].to(device)
            generator = torch.Generator(device=device).manual_seed(SEED+current*world+rank)
            optimizer.zero_grad(set_to_none=True)
            l1,kl = model(batch,generator)
            loss = l1+BETA*kl
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(vae.parameters(),1).item()
            metrics = torch.stack((l1.detach(),kl.detach(),loss.detach()))
            dist.all_reduce(metrics)
            if not (torch.isfinite(metrics).all().item() and math.isfinite(grad) and grad > 0):
                raise ValueError("Expected finite reconstruction, KL and real gradients")
            optimizer.step()
            if any(torch.equal(old,m.conv_in.weight) for old,m in zip(pre,(vae.encoder,vae.decoder))):
                raise ValueError("Expected real random-training updates in encoder and decoder")
            checkpoint = output/f"checkpoint-{current+1}"
            if rank == 0:
                checkpoint.mkdir()
                torch.save(dict(model=vae.state_dict(),optimizer=optimizer.state_dict()),checkpoint/"state.pt")
            dist.barrier()
            torch.save(dict(cpu=torch.get_rng_state(),hip=torch.cuda.get_rng_state()),
                       checkpoint/f"rng-{rank:03d}.pt")
            dist.barrier()
            if rank == 0:
                write(checkpoint/"manifest.json",dict(files={n:digest(checkpoint/n) for n in names},
                      global_step=current+1,signature=signature))
                write(output/f"update-{current+1}.json",dict(global_step=current+1,
                      train_image_id_sha256=identity([x["id"] for x in train_order(admitted["train"],current,world)]),
                      metrics=dict(zip(("l1","kl","loss"),(metrics/world).tolist())),grad_norm=grad))
        totals = torch.zeros(3,device=device,dtype=torch.float64)
        with torch.no_grad():
            for row in admitted["dev"][rank::world]:
                l1,kl = model.module(pixels(root,row,RESOLUTION,torch)[0].to(device))
                totals += torch.stack((l1,kl,torch.ones_like(l1)))
        dist.all_reduce(totals)
        if not torch.isfinite(totals).all().item() or totals[2].item()!=6:
            raise ValueError("All six independent development inputs must produce finite metrics")
        if rank == 0:
            write(output/"result.json",dict(step=os.environ["SLURM_JOB_ID"]+"."+os.environ["SLURM_STEP_ID"],
                  parameters=count, world=world, pretrained_weight_bytes_loaded=0, updates=2-step,
                  optimizer_global_step=2, dev_images=6, dev_l1=(totals[0]/6).item(),
                  dev_kl=(totals[1]/6).item(), config_sha256=VAE_CONFIG_SHA, resumed=bool(resume)))
    finally:
        dist.destroy_process_group()


def main():
    parser = ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase",required=True)
    make = phases.add_parser("prepare")
    make.add_argument("project",type=Path)
    make.add_argument("output",type=Path)
    for phase in ("worker","fit"):
        target = phases.add_parser(phase)
        if phase == "worker":
            target.add_argument("project",type=Path)
            target.add_argument("--parent",required=True)
            target.add_argument("--port",required=True,type=int)
        target.add_argument("bundle",type=Path)
        target.add_argument("output",type=Path)
        target.add_argument("--plan-sha",required=True)
        target.add_argument("--nodes",nargs="+",required=True)
        target.add_argument("--resume",type=Path)
    a = parser.parse_args()
    if a.phase == "prepare":
        print(json.dumps({"plan_sha256":prepare(a.project.resolve(strict=True),a.output.resolve())}))
    elif a.phase == "worker":
        worker(a.project.resolve(strict=True),a.bundle,a.output,a.plan_sha,a.parent,a.nodes,a.port,a.resume)
    else:
        fit(a.bundle,a.output,a.plan_sha,a.nodes,a.resume)


if __name__ == "__main__":
    main()
