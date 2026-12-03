"""Apply fixed training-only prompt dropout in an isolated SDXL reference bundle."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import TemporaryDirectory

from materialize_min_snr import BASE_FILES, SHARED_FILES, TRAINER, change, frozen_bytes


REFERENCE_SHA = "c6c59f56c3e88a29b72ffe33088e47210ecd20714050b126e2f169617dc9b045"
CONTROLLER_SHA = "8466cd81baa255e78e75ce148a22a6ed68a1e8a1e39aca22ae2aa28a50f62103"
ADMITTED_SHA = "90a9e12bf6abb2acb5a2ddb905a8d10fd58014cb3888677d7eb300b9d296c982"


def worker_source(text):
    text = change(text,
        "def forward(config, sample, seeds, model, pipeline, scheduler, root, device, torch):\n",
        "def forward(config, sample, seeds, model, pipeline, scheduler, root, device, torch, *, use_empty=False):\n")
    text = change(text,
        '        embeds, _, pooled, _ = pipeline.encode_prompt(prompt=sample["caption"], device=device, do_classifier_free_guidance=False)\n',
        '        prompt = "" if use_empty else sample["caption"]\n'
        '        embeds, _, pooled, _ = pipeline.encode_prompt(prompt=prompt, device=device, do_classifier_free_guidance=False)\n')
    text = change(text, '| {"world": world})',
                  '| {"world": world, "prompt_dropout": "sha256-global-slot-10-percent-v1"})')
    text = change(text, "    start = 0\n    if config.get(\"resume\"):\n",
        "    if config.get(\"resume\"):\n"
        "        raise ValueError(\"This fixed-dose candidate is a fresh paired run\")\n"
        "    if adapter_identity(trainable, torch) != config[\"reference_initial_adapter\"]:\n"
        "        raise ValueError(\"Actual initialization differs from the .4214 baseline\")\n"
        "    start = 0\n    if config.get(\"resume\"):\n")
    anchor = "                               model, pipeline, noises, root, device, torch)\n"
    text = change(text, anchor,
        "                               model, pipeline, noises, root, device, torch,\n"
        "                               use_empty=int(identity([\"sdxl-cfg-drop-v1\", config[\"seed\"], step, slot]), 16)*10 < 2**256)\n")
    return change(text, "    batches = Batches(len(training), config[\"batch\"], config[\"seed\"])\n",
        "    batches = Batches(len(training), config[\"batch\"], config[\"seed\"])\n"
        "    if rank == 0:\n"
        "        choices = [[slot for slot in range(config[\"batch\"]) if int(identity(\n"
        "            [\"sdxl-cfg-drop-v1\", config[\"seed\"], step, slot]), 16)*10 < 2**256]\n"
        "            for step in range(config[\"steps\"])]\n"
        "        write(out / \"prompt-dropout.json\", dict(policy=\"sha256-global-slot-10-percent-v1\",\n"
        "            drop_total=sum(map(len, choices)), planned_exposures=config[\"batch\"]*config[\"steps\"],\n"
        "            drop_by_step=list(map(len, choices)), drop_slot_sha256=identity(choices)))\n")


def launcher_source(text):
    text = change(text, "    project, run = args.project.resolve(), args.run.resolve()\n",
        "    if (args.scope, args.steps, args.stop_after, args.save_steps, args.resolution, args.seed, args.learning_rate,\n"
        "            args.objective, args.reference_initial_adapter, args.manifest_sha) != (\n"
        "            \"pilot\", 80, 80, 20, 512, 20260911, 0.0001, \"native-mse\",\n"
        "            \"8784eab675398e9be2eb382d21e3765f0f7973d77a23ba234f5b64051187ba78\",\n"
        "            \"098ce415505a1d3b4ea52f12e33bebc993f43d59d3bbe9ad3e5e904bdf49748c\") or args.resume:\n"
        "        raise ValueError(\"Prompt dropout has a single frozen fresh .4214 comparison recipe\")\n"
        "    project, run = args.project.resolve(), args.run.resolve()\n")
    text = change(text, '    job["admitted_sha"] = digest(data_path)\n',
        '    job["admitted_sha"] = digest(data_path)\n'
        f'    if job["admitted_sha"] != "{ADMITTED_SHA}":\n'
        '        raise ValueError("Data admission differs from the .4214 frozen input")\n')
    return change(text, '                                              else "UNet Attention LoRA · 原 MSE"),',
                  '                                              else "UNet Attention LoRA · 10% 文本条件 dropout"),')


def bundle(base, reference):
    frozen_bytes(Path(__file__).with_name("materialize_min_snr.py"),CONTROLLER_SHA)
    pins = json.loads(frozen_bytes(reference,REFERENCE_SHA))["source_files"]
    if set(pins) != SHARED_FILES | {TRAINER + name for name in BASE_FILES}:
        raise ValueError("Frozen .4214 trainer file roster differs")
    files = {f"tools/{name}":frozen_bytes(base/PurePosixPath(name),pin) for name,pin in pins.items()}
    for name, transform in (("worker.py",worker_source),("launch.py",launcher_source)):
        key = "tools/"+TRAINER+name
        files[key] = transform(files[key].decode("utf-8").replace("\r\n","\n")).encode()
    for path,b in files.items():
        compile(b,path,"exec")
    return files


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("base_tools",type=Path)
    ap.add_argument("reference",type=Path)
    ap.add_argument("--install",type=Path)
    a = ap.parse_args()
    files = bundle(a.base_tools,a.reference)
    report = dict(schema=1,base_claim_sha256=REFERENCE_SHA,
                  source_files={name:sha256(raw).hexdigest() for name,raw in files.items()})
    if a.install:
        dst = a.install.absolute()
        kind = subprocess.check_output(["findmnt","-n","-o","FSTYPE","-T",str(dst.parent)],text=True).strip()
        if dst.exists() or dst.is_symlink() or kind not in {"nfs","nfs4","afs","openafs"}:
            raise ValueError("The new source bundle must go to an unused shared path")
        with TemporaryDirectory(prefix=".sdxl-cfg-dropout-",dir=dst.parent) as tmp:
            folder = Path(tmp)/"bundle"
            for name,raw in files.items():
                item = folder/name
                item.parent.mkdir(parents=True,exist_ok=True)
                item.write_bytes(raw)
            (folder/"source.json").write_text(json.dumps(report,sort_keys=True)+"\n",encoding="utf-8")
            folder.rename(dst)
    print(json.dumps(report,sort_keys=True))


if __name__=="__main__":
    main()
