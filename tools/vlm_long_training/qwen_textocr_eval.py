"""Evaluate base and Qwen TextOCR adapters on a frozen image-group blind set."""

from argparse import ArgumentParser
from collections import defaultdict
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys

from textocr_score import read_index, report


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ARMS = ("base", "adapter")
CELLS = {f"{i},{j}" for i in range(1, 5) for j in range(1, 5)}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def pin(path, checksum):
    if digest(path) != checksum:
        raise ValueError(f"Frozen input differs: {path.name}")
    return path


def emit(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, sort_keys=True)
        stream.write("\n")


def prompts(project, claim):
    data = project / claim["data"]
    rows = read_index(pin(data / "blind/dev-inputs.jsonl", claim["prompts_sha256"]))
    images = defaultdict(set)
    for key, row in rows.items():
        group, cell = key.split(":")
        [image] = row["images"]
        [message] = row["messages"]
        path = Path(image).resolve(strict=True)
        if (cell not in CELLS or path.stem != group or not path.is_relative_to(project)
                or message["role"] != "user" or not message["content"].startswith("<image>\n")):
            raise ValueError("Invalid Qwen heldout group, image or prompt")
        images[group].add(cell)
    if (len(images) != claim["image_groups"] or len(rows) != claim["regions"]
            or any(cells != CELLS for cells in images.values())):
        raise ValueError("Incomplete region grid")
    return rows


def frozen_checkpoint(project, c):
    run = project / c["training_run"]
    receipt = read(pin(run / "train-result.json", c["training_result_sha256"]))
    cp = (run / "model-output" / f"checkpoint-{c['saved_step']}").resolve(strict=True)
    if (receipt["slurm"] != c["training_step"] or receipt["step"] != c["saved_step"]
            or Path(receipt["checkpoint"]).resolve(strict=True) != cp
            or read(cp / "trainer_state.json")["global_step"] != c["saved_step"]):
        raise ValueError("Checkpoint or terminal training identity differs")
    for name, value in c["adapter_sha256"].items():
        pin(cp / name, value)
    return cp


def placement(c):
    from collect_cluster_workbench_slurm import read as query, fields
    parent = c["parent"]
    job, = map(fields, query("scontrol", "show", "job", "-o", parent))
    nodes = set(c["nodes"])
    if (job["JobId"] != parent or job["JobState"] != "RUNNING" or not job["UserId"].endswith(f"({os.getuid()})")
            or not nodes <= set(query("scontrol", "show", "hostnames", job["NodeList"]))):
        raise ValueError("Requested nodes are outside the active owned parent")
    for r in map(fields, query("scontrol", "show", "step", "-o", parent)):
        if r.get("Name") == c["label"]:
            raise ValueError("A matching evaluation step already exists")
        if (r.get("State") in {"RUNNING", "PENDING", "COMPLETING", "TIMEOUT"} and "gres/dcu=" in r.get("TRES", "")
                and nodes.intersection(query("scontrol", "show", "hostnames", r["NodeList"]))):
            raise ValueError("Requested evaluation node overlaps a GPU step")


def rank_config(project, c):
    rank, local = (int(os.environ[k]) for k in ("SLURM_PROCID", "SLURM_LOCALID"))
    world = len(c["nodes"]) * 8
    if not (os.environ["SLURM_JOB_ID"] == c["parent"] and os.environ["SLURM_STEP_ID"].isdecimal()
            and int(os.environ["SLURM_NTASKS"]) == world and 0 <= rank < world and 0 <= local < 8):
        raise ValueError("Unexpected Slurm rank geometry")
    directory = project / c["output"] / f"rank-{rank:04d}"
    directory.mkdir()
    for name in ("HOME", "HF_HOME", "MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR", "XDG_CACHE_HOME"):
        path = directory / name.lower()
        path.mkdir()
        os.environ[name] = str(path)
    return rank, local, world, directory


def load_engine(model_path, device, token_limit):
    import torch
    from swift.infer_engine import RequestConfig, TransformersEngine
    from swift.model import get_model_processor
    from swift.template import get_template

    model, processor = get_model_processor(str(model_path), model_type="qwen3_vl", load_model=True,
                                           download_model=False, device_map={"": device}, torch_dtype=torch.bfloat16,
                                           attn_impl="sdpa")
    if model.config.model_type != "qwen3_vl" or getattr(model, "peft_config", {}):
        raise ValueError("Expected the original bare Qwen3-VL model")
    model.eval().requires_grad_(False)
    template = get_template(processor, template_type="qwen3_vl", max_length=4096, max_pixels=262144,
                            truncation_strategy="raise")
    if template.template_meta.template_type != "qwen3_vl":
        raise ValueError("Resolved template differs")
    engine = TransformersEngine(model, template=template, max_batch_size=1)
    config = RequestConfig(max_tokens=token_limit, temperature=0, num_beams=1, n=1, stream=False)
    resolved = engine._prepare_generation_config(config)
    if resolved.do_sample or resolved.num_beams != 1 or resolved.max_new_tokens != token_limit:
        raise ValueError("Evaluation decoding options differ")
    return engine, config


def worker_device(local, rt):
    from importlib.metadata import version
    import torch

    versions = rt["evaluation_package_versions"]
    if any(version(name) != wanted for name, wanted in versions.items()):
        raise ValueError("Frozen Swift package versions differ")
    visible = torch.cuda.device_count()
    if visible not in (1, 8) or torch.version.hip != "6.3.26113":
        raise ValueError("Unexpected visible DCU allocation")
    device = 0 if visible == 1 else local
    torch.cuda.set_device(device)
    hip = ctypes.CDLL("libamdhip64.so")
    address = ctypes.create_string_buffer(32)
    if hip.hipDeviceGetPCIBusId(address, len(address), device) != 0:
        raise ValueError("Could not identify the physical DCU")
    return device, address.value.decode("ascii")


def worker(project, c, rt):
    from swift.infer_engine import AdapterRequest

    rank, local, world, out = rank_config(project, c)
    device, pci = worker_device(local, rt)
    cp = frozen_checkpoint(project, c)
    whole = prompts(project, c)
    groups = sorted({key.split(":")[0] for key in whole})
    chosen = set(groups[rank::world])
    rows = [row for key, row in whole.items() if key.split(":")[0] in chosen]
    engine, config = load_engine(project / c["model"], device, c["max_new_tokens"])
    request_adapter = AdapterRequest(name="textocr_eval", path=str(cp))
    files = {}
    for arm in ARMS:
        source = out / f"{arm}.jsonl"
        selected = request_adapter if arm == "adapter" else None
        write_predictions(source, rows, engine, config, selected)
        files[arm] = digest(source)
    emit(out / "receipt.json", dict(rank=rank, host=socket.gethostname().split(".")[0], pci=pci,
                                    slurm=c["parent"] + "." + os.environ["SLURM_STEP_ID"], files=files,
                                    questions=len(rows), prompt_sha256=c["prompts_sha256"]))


def write_predictions(source, rows, engine, config, adapter):
    import torch
    from swift.infer_engine import InferRequest

    with source.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            record = dict(id=row["id"])
            try:
                request = InferRequest(messages=row["messages"], images=row["images"])
                with torch.inference_mode():
                    response, = engine.infer([request], config, use_tqdm=False, adapter_request=adapter)
                if isinstance(response, BaseException):
                    raise response
                choice, = response.choices
                if adapter is not None and "textocr_eval" not in getattr(engine.model, "peft_config", {}):
                    raise ValueError("Evaluation adapter did not load")
                if not isinstance(choice.message.content, str):
                    raise ValueError("Invalid model response")
                record.update(text=choice.message.content, finish_reason=choice.finish_reason)
            except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as error:
                record.update(finish_reason="error", error=type(error).__name__)
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()


def terminal(step):
    from vlm_long_training.gqa_predict import recorded_success
    if not recorded_success(step):
        raise ValueError("Expected successful original terminal accounting")


def grade(project, c, rows):
    home = project / c["output"]
    world = len(c["nodes"]) * 8
    seen, steps, parts = set(), set(), {}
    merged = {arm: {} for arm in ARMS}
    groups = sorted({key.split(":")[0] for key in rows})
    for rank in range(world):
        out = home / f"rank-{rank:04d}"
        receipt = read(out / "receipt.json")
        identity = (receipt["host"], receipt["pci"])
        assigned = set(groups[rank::world])
        expected = {key for key in rows if key.split(":")[0] in assigned}
        if (identity in seen or identity[0] not in c["nodes"] or receipt["rank"] != rank
                or receipt["questions"] != len(expected) or receipt["prompt_sha256"] != c["prompts_sha256"]):
            raise ValueError("Rank receipt or device mapping differs")
        seen.add(identity)
        steps.add(receipt["slurm"])
        parts[str(rank)] = digest(out / "receipt.json")
        for arm in ARMS:
            values = read_index(pin(out / f"{arm}.jsonl", receipt["files"][arm]))
            if set(values) != expected or values.keys() & merged[arm].keys():
                raise ValueError("Missing or duplicate recorded region")
            merged[arm].update(values)
    step, = steps
    terminal(step)
    gold = read_index(pin(project / c["data"] / "blind/dev-gold.jsonl", c["gold_sha256"]))
    if gold.keys() != rows.keys():
        raise ValueError("Frozen prompts and gold IDs differ")
    outcome = report(gold, merged["base"], merged["adapter"])
    emit(home / "result.json", dict(outcome, slurm=step, training_step=c["training_step"], ranks=parts,
                                    prompt_sha256=c["prompts_sha256"], gold_sha256=c["gold_sha256"]))


def submit(project, claim, runtime, c, rt):
    terminal(c["training_step"])
    frozen_checkpoint(project, c)
    pin(project / c["data"] / "data/data.json", c["data_manifest_sha256"])
    pin(project / c["data"] / "blind/dev-gold.jsonl", c["gold_sha256"])
    for name, value in c["model_pins"].items():
        pin(project / c["model"] / name, value)
    rows = prompts(project, c)
    out = project / c["output"]
    placement(c)
    out.mkdir(mode=0o700)
    emit(out / "intent.json", dict(training_step=c["training_step"], nodes=c["nodes"], regions=len(rows),
                                   image_groups=c["image_groups"], prompt_sha256=c["prompts_sha256"]))
    nodes = c["nodes"]
    binds = [f"{project}:{project}:ro", f"{out}:{out}:rw", "/opt/hyhal:/opt/hyhal:ro"]
    binds += [f"{src}:{dest}:ro" for src, dest in rt["bind_ro"].items()]
    env = ["PYTHONPATH="+":".join(rt["pythonpath"]), "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1",
           "PYTHONNOUSERSITE=1", "OMP_NUM_THREADS=1"]
    worker_argv = ["env", *env, "python3", "-B", str(Path(__file__).resolve()), "worker", str(project), str(claim), str(runtime)]
    shell = "set -e; source /opt/dtk/env.sh; exec " + shlex.join(worker_argv)
    argv = ["srun", f"--jobid={c['parent']}", f"--job-name={c['label']}", "--exact", "--exclusive", "--immediate=60",
            f"--nodes={len(nodes)}", f"--nodelist={','.join(nodes)}", f"--ntasks={len(nodes)*8}",
            "--ntasks-per-node=8", "--gres=dcu:8", "--mem=224000M", "--kill-on-bad-exit=0", f"--time={c['minutes']}",
            rt["apptainer"], "exec", "--rocm", "--no-home", "--bind", ",".join(binds), rt["container"], "/bin/bash", "-c", shell]
    subprocess.run(argv, check=True)
    grade(project, c, rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("submit", "worker"))
    for name in ("project", "claim", "runtime"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    c = read(args.claim)
    rt = read(pin(args.runtime, c["runtime_sha256"]))
    if args.action == "worker":
        worker(project, c, rt)
    else:
        submit(project, args.claim, args.runtime, c, rt)


if __name__ == "__main__":
    main()
