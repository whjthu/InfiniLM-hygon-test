"""Install an independent Min-SNR variant of a byte-pinned SDXL bundle."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
from tempfile import TemporaryDirectory


TRAINER = "sdxl_long_training/"
BASE_FILES = {"checkpoint.py", "data.py", "launch.py", "worker.py"}
SHARED_FILES = {
    "cluster_node_heartbeat.py", "cluster_workbench_training.py", "collect_cluster_workbench_slurm.py",
    "m01_training.py", "prepare_m01_textvqa.py", "read_training_slurm_membership.py", "run_training_flow.py",
    "sample_training80_busy.py", "training_dispatch_allocation.py", "training_pipeline_contracts.py", "tuning_queue.py",
}


def change(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one source anchor: {before!r}")
    return source.replace(before, after, 1)


def worker_source(source):
    source = change(source, "from checkpoint import restore, save, verify\n",
                    "from checkpoint import restore, save, verify\nfrom min_snr import loss_weights\n")
    source = change(source, "def forward(config, sample, seeds, model, pipeline, scheduler, root, device, torch):\n",
                    "def forward(config, sample, seeds, model, pipeline, scheduler, root, device, torch, *, training=False):\n")
    source = change(source,
        "        t = torch.randint(scheduler.config.num_train_timesteps, (1,), generator=rng(torch, tseed)).to(device)\n",
        "        cpu_t = torch.randint(scheduler.config.num_train_timesteps, (1,), generator=rng(torch, tseed))\n"
        "        t = cpu_t.to(device)\n")
    source = change(source, "    return torch.nn.functional.mse_loss(value.float(), target.float(), reduction=\"mean\")\n",
        "    mse = torch.nn.functional.mse_loss(value.float(), target.float(), reduction=\"mean\")\n"
        "    if training and config.get(\"objective\") == \"min-snr-mse\":\n"
        "        return mse * config[\"min_snr_weights\"][cpu_t.item()]\n"
        "    return mse\n")
    source = change(source, '| {"world": world})',
        '| {"world": world, "objective": config["objective"], "snr_gamma": config["snr_gamma"]})')
    source = change(source, "    pipeline, noises, trainable, export, set_adapter = build(config, device, torch)\n",
        "    pipeline, noises, trainable, export, set_adapter = build(config, device, torch)\n"
        "    if config[\"objective\"] == \"min-snr-mse\":\n"
        "        alphas = noises.alphas_cumprod.tolist()\n"
        "        target = noises.config.prediction_type\n"
        "        gamma = config[\"snr_gamma\"]\n"
        "        weights = loss_weights(alphas, target, gamma)\n"
        "        if len(weights) != noises.config.num_train_timesteps:\n"
        "            raise ValueError(\"Invalid scheduler timestep table\")\n"
        "        config[\"min_snr_weights\"] = weights\n"
        "        if rank == 0:\n"
        "            write(out / \"min-snr.json\", dict(gamma=gamma, prediction_type=target, timesteps=len(weights),\n"
        "                alphas_sha256=identity(alphas), weights_sha256=identity(weights),\n"
        "                min_weight=min(weights), max_weight=max(weights)))\n")
    check_initial = (
        "    initial = adapter_identity(trainable, torch)\n"
        "    same_signature(initial, world, dist)\n"
        "    if config.get(\"reference_initial_adapter\") and initial != config[\"reference_initial_adapter\"]:\n"
        "        raise ValueError(\"Actual initial adapter differs from the paired reference\")\n")
    source = change(source, "    initial = adapter_identity(trainable, torch)\n    same_signature(initial, world, dist)\n",
                    "    segment_start = adapter_identity(trainable, torch)\n    same_signature(segment_start, world, dist)\n")
    source = change(source, "    start = 0\n    if config.get(\"resume\"):\n",
                    check_initial + "    start = 0\n    if config.get(\"resume\"):\n")
    source = change(source, "                               model, pipeline, noises, root, device, torch)\n",
                    "                               model, pipeline, noises, root, device, torch, training=True)\n")
    return change(source, "        if not latest or final == initial:\n",
                  "        if not latest or final == segment_start:\n")


def launcher_source(source):
    source = change(source, 'SOURCE_FILES = ("data.py", "checkpoint.py", "worker.py", "launch.py")',
                    'SOURCE_FILES = ("data.py", "checkpoint.py", "worker.py", "launch.py", "min_snr.py")')
    source = change(source, "    project, run = args.project.resolve(), args.run.resolve()\n",
        "    if args.objective != \"min-snr-mse\" or not (args.snr_gamma and math.isfinite(args.snr_gamma)\n"
        "            and args.snr_gamma > 0 and re.fullmatch(r\"[a-f0-9]{64}\", args.reference_admitted_sha or \"\")):\n"
        "        raise ValueError(\"Min-SNR requires a positive gamma and a verified original data admission SHA\")\n"
        "    project, run = args.project.resolve(), args.run.resolve()\n")
    source = change(source, "                objective=args.objective, foreground_weight=args.foreground_weight,\n",
        "                objective=args.objective, foreground_weight=args.foreground_weight,\n"
        "                snr_gamma=args.snr_gamma, reference_admitted_sha=args.reference_admitted_sha,\n")
    source = change(source, '    job["admitted_sha"] = digest(data_path)\n',
        '    job["admitted_sha"] = digest(data_path)\n'
        '    if job["admitted_sha"] != job["reference_admitted_sha"]:\n'
        '        raise ValueError("Admitted byte sequence differs from the native control")\n')
    source = change(source, 'method=("UNet Attention LoRA · 前景加权 MSE"\n'
                    '                                              if job.get("objective") == "foreground-weighted-mse"\n'
                    '                                              else "UNet Attention LoRA · 原 MSE"),',
                    'method=f"UNet Attention LoRA · Min-SNR γ={job[\'snr_gamma\']:g}",')
    source = change(source, 'repo_script="tools/sdxl_long_training/worker.py"',
                    'repo_script="tools/sdxl_long_training/materialize_min_snr.py"')
    return change(source,
        '        cfg.add_argument("--objective", choices=("native-mse", "foreground-weighted-mse"), default="native-mse")\n',
        '        cfg.add_argument("--objective", choices=("min-snr-mse",), required=True)\n'
        '        cfg.add_argument("--snr-gamma", type=float, required=True)\n'
        '        cfg.add_argument("--reference-admitted-sha", required=True)\n')


def frozen_bytes(path, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular source file: {path}")
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Source SHA differs: {path.name}")
    return data


def bundle(base, reference, reference_sha, helper, helper_sha):
    pins = json.loads(frozen_bytes(reference, reference_sha))["source_files"]
    if set(pins) != SHARED_FILES | {TRAINER + name for name in BASE_FILES}:
        raise ValueError("Base training bundle source list differs")
    files = {f"tools/{name}": frozen_bytes(base / PurePosixPath(name), pin) for name, pin in pins.items()}
    transformations = {"launch.py": launcher_source, "worker.py": worker_source}
    for name, transform in transformations.items():
        key = "tools/" + TRAINER + name
        source = files[key].decode("utf-8").replace("\r\n", "\n")
        files[key] = transform(source).encode("utf-8")
    files["tools/" + TRAINER + "min_snr.py"] = frozen_bytes(helper, helper_sha)
    for path, data in files.items():
        compile(data, path, "exec")
    return files


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base_tools", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--reference-sha", required=True)
    parser.add_argument("--helper-sha", required=True)
    parser.add_argument("--install", type=Path)
    args = parser.parse_args()
    files = bundle(args.base_tools, args.reference, args.reference_sha,
                   Path(__file__).with_name("min_snr.py"), args.helper_sha)
    result = {"schema": 1, "reference_sha256": args.reference_sha,
              "source_files": {name: sha256(data).hexdigest() for name, data in files.items()}}
    if args.install:
        target = args.install.absolute()
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        filesystem = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "--target", str(target.parent)],
                                             text=True).strip()
        if filesystem not in {"nfs", "nfs4", "afs", "openafs"}:
            raise ValueError("Expected shared AFS or NFS")
        with TemporaryDirectory(dir=target.parent, prefix=".min-snr-") as temp:
            stage = Path(temp) / "bundle"
            for name, data in files.items():
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            (stage / "source.json").write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")
            stage.rename(target)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
