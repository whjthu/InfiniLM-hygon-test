"""Run three pinned InternVL arms across DCUs using the native Swift generator."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
from time import monotonic, sleep

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cluster_node_heartbeat import write_snapshot
from m01_training import _parent_node_list, scheduler
from prepare_m01_textvqa import file_hash, shared
from training_pipeline_contracts import need, relative_file
from vlm_long_training import launch, score_gqa
from tuning_queue import user_held_nodes


ARMS = score_gqa.ARMS
CAP = 64
CHECKPOINT_FILES = ("adapter_config.json", "adapter_model.safetensors")
NATIVE = {"internvl": ("internvl", "internvl_hf", 4096, 504, 43_646_976, 64),
          "gemma": ("gemma3_vision", "gemma3_vision", 512, 476, 29_802_496, 64)}
PACKAGE_VERSIONS = {"ms-swift": "4.4.2", "transformers": "5.5.0", "peft": "0.19.1", "accelerate": "1.14.0",
                    "torch": "2.10.0+das.opt1.dtk2604.2606161421.g91a580", "tokenizers": "0.22.2"}


def evaluation_package_versions(config):
    versions = config.get("evaluation_package_versions", PACKAGE_VERSIONS)
    need(isinstance(versions, dict) and versions.keys() == PACKAGE_VERSIONS.keys()
         and all(isinstance(v, str) and re.fullmatch(r"[0-9A-Za-z.+_-]{1,120}", v)
                 for v in versions.values()), "Require the complete exact evaluation provider versions")
    return versions


def evaluation_runtime(project, path):
    config = launch.runtime_at(project, path, optional_fields=("evaluation_package_versions",))
    evaluation_package_versions(config)
    return config


def binding(project, path):
    result = relative_file(project, path)
    return {"path": result.relative_to(project).as_posix(), "sha256": file_hash(result)}


def emit(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write("\n")


def prepare_prompts(project, plan_name, plan_sha, output):
    raw = score_gqa.exact(project, {"path": plan_name, "sha256": plan_sha})
    plan = json.loads(raw)
    planned, _ = score_gqa.load_plan(project, raw)
    questions = json.loads(score_gqa.exact(project, plan["gold"]))
    prompts = []
    for key, row in planned.items():
        prompt = questions[key]["question"]
        need(isinstance(prompt, str) and 0 < len(prompt.strip()) <= 4096 and "<image>" not in prompt,
             "Publisher question must be one answer-free text prompt")
        prompts.append({"question_id": key, "question": prompt, "media": row["media"]})
    emit(output, {"schema": 1, "plan_sha256": plan_sha, "prompts": prompts})


def read_prompts(project, name, digest, model="internvl"):
    plan = json.loads(score_gqa.exact(project, {"path": name, "sha256": digest}))
    expected_keys = {"schema", "plan_sha256", "prompts"} if model == "internvl" else {"schema", "plan_sha256", "prompts", "model"}
    need(plan.keys() == expected_keys and plan.get("model", "internvl") == model and plan["schema"] == 1
         and score_gqa.is_sha(plan["plan_sha256"]), "Invalid answer-free prompt file")
    questions = set()
    for row in plan["prompts"]:
        need(row.keys() == {"question_id", "question", "media"} and row["question_id"] not in questions,
             "Prompt carries an unsupported field or repeated question")
        questions.add(row["question_id"])
    need(questions, "No frozen prompts were assigned")
    return plan


def base_identity(runtime):
    prefix = str(runtime["model"]) + os.sep
    weights = sorted((Path(file).relative_to(runtime["model"]).as_posix(), digest)
                     for file, digest in runtime["pins"].items() if file.startswith(prefix))
    need(weights, "Base model has no artifact pins")
    return score_gqa.digest(json.dumps(weights, separators=(",", ":")).encode())


def adapter_bindings(project, runtime, ref, verify_bytes, model="internvl"):
    doc = launch.read(ref)
    patterns = (set(ARMS[1:]),) if model == "internvl" else ({"candidate"}, set(ARMS[1:]))
    need(doc.keys() == {"schema", "base_checkpoint_sha256", "adapters"} and doc["schema"] == 1
         and set(doc["adapters"]) in patterns, "Expected all frozen adapter arms")
    base = base_identity(runtime)
    need(doc["base_checkpoint_sha256"] == base, "Base checkpoint pins do not match the target runtime")
    bound = {"baseline": (base, None)}
    for arm, item in doc["adapters"].items():
        directory = relative_file(project, item["path"])
        pins = item["members"]
        need(pins.keys() == set(CHECKPOINT_FILES) and all(score_gqa.is_sha(digest) for digest in pins.values()),
             "Adapter config and weights SHA-256 are required")
        if verify_bytes:
            for key, pin in pins.items():
                need(file_hash(directory / key) == pin, f"Exact bytes differ for {arm}/{key}")
        bound[arm] = (pins["adapter_model.safetensors"], directory)
    need(len({sha for sha, _ in bound.values()}) == len(bound), "Model arms are not distinct")
    return bound


def disposition(tokens, eos, pad, cap=CAP):
    need(tokens and len(tokens) <= cap, "Empty or out of budget generation")
    for i, value in enumerate(tokens):
        if value in eos:
            need(all(t == pad for t in tokens[i+1:]), "Unexpected nonpadding after EOS")
            return "ok"
    return "cap" if len(tokens) == cap else "failed"


def native_provider(runtime, local, allocated_per_node, provider="internvl"):
    import ctypes
    from importlib.metadata import version
    import torch
    from swift.infer_engine import AdapterRequest, InferRequest, RequestConfig, TransformersEngine
    from swift.model import get_model_processor
    from swift.template import get_template

    expected = evaluation_package_versions(runtime)
    installed = {name: version(name) for name in expected}
    changed = {name: (value, installed[name]) for name, value in expected.items() if installed[name] != value}
    need(not changed, f"Pinned native evaluation package versions differ: {changed}")
    visible = torch.cuda.device_count()
    need(torch.version.hip == "6.3.26113" and not torch.version.cuda and visible in {1, allocated_per_node},
         "Unexpected allocated HIP geometry")
    device = 0 if visible == 1 else local
    torch.cuda.set_device(device)
    library = ctypes.CDLL("libamdhip64.so")
    address = ctypes.create_string_buffer(32)
    need(library.hipDeviceGetPCIBusId(address, len(address), device) == 0, "HIP PCI query failed")
    pci = address.value.decode("ascii").lower()
    need(re.fullmatch(r"(?:[0-9a-f]{4,8}:)?[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", pci), "Unexpected PCI identity")
    model_type, template_type, max_length, tensor_count, adapter_numel, cap = NATIVE[provider]
    model, processor = get_model_processor(str(runtime["model"]), model_type=model_type, load_model=True,
                                           download_model=False, device_map={"": device},
                                           torch_dtype=torch.bfloat16, attn_impl="sdpa")
    need(processor.model_meta.template == template_type and not hasattr(model, "peft_config"),
         "Original native template and unadapted base required")
    model.eval().requires_grad_(False)
    template = get_template(processor, template_type=template_type, max_length=max_length, max_pixels=262144,
                            padding_side="right", padding_free=False, truncation_strategy="raise")
    engine = TransformersEngine(model, template=template, max_batch_size=1)
    config = RequestConfig(max_tokens=cap, temperature=0, num_beams=1, n=1, stream=False,
                           return_details=True, stop=[])
    from vlm.runtime.first_update_audit import fingerprint
    observations = {}
    expected_adapter = None
    verified = set()
    generate, ids, collate = template.generate, template.get_generate_ids, template.data_collator

    def audit_collate(*args, **kwargs):
        value = collate(*args, **kwargs)
        need("input_sha" not in observations and value.get("labels") is None
             and 0 < value["input_ids"].shape[-1] <= max_length and value.get("pixel_values") is not None,
             "Native collation must carry only the same user and image inputs")
        sealed = {name: {k: v for k, v in fingerprint(payload).items() if k != "floating_l2"}
                  for name, payload in value.items()}
        observations["input_sha"] = score_gqa.digest(json.dumps(sealed, sort_keys=True).encode())
        return value

    def audit_generate(*args, **kwargs):
        dc = kwargs["generation_config"]
        need(not dc.do_sample and dc.num_beams == 1 and dc.max_new_tokens == cap and not engine.model.training,
             "Actual native decoding configuration changed")
        if expected_adapter is None:
            need(engine.model is model and not kwargs.get("adapter_names"), "Base arm accidentally enabled an adapter")
        else:
            arm, directory, pin = expected_adapter
            need(kwargs.get("adapter_names") == [arm] and engine.model.get_base_model() is model,
                 "Model engine did not select the requested adapter")
            if arm not in verified:
                from safetensors.torch import load_file
                path = directory / "adapter_model.safetensors"
                need(file_hash(path) == pin, "Adapter changed at model load")
                state = load_file(str(path), device="cpu")
                existing = dict(engine.model.named_parameters())
                need(len(state) == tensor_count and sum(t.numel() for t in state.values()) == adapter_numel
                     and all(torch.equal(existing[k.replace(".lora_A.", f".lora_A.{arm}.")
                     .replace(".lora_B.", f".lora_B.{arm}.")].detach().cpu(), v) for k, v in state.items()),
                     "The loaded native adapter does not match its pinned tensors")
                verified.add(arm)
        eos = dc.eos_token_id if isinstance(dc.eos_token_id, list) else [dc.eos_token_id]
        need(eos and all(type(t) is int for t in eos), "Native generator lacks a concrete EOS identity")
        observations["eos"] = eos
        return generate(*args, **kwargs)

    def audit_ids(*args, **kwargs):
        value = ids(*args, **kwargs)
        need("tokens" not in observations and value.ndim == 2 and value.shape[0] == 1, "Expected exactly one generated sequence")
        observations["tokens"] = value[0].detach().cpu().tolist()
        return value

    template.generate, template.get_generate_ids, template.data_collator = audit_generate, audit_ids, audit_collate

    def predict(prompt, media, arm, pin, adapter):
        nonlocal expected_adapter
        observations.clear()
        expected_adapter = (arm, adapter, pin) if adapter else None
        request = InferRequest(messages=[{"role": "user", "content": "<image>\n" + prompt}], images=[str(media)])
        adapter_request = AdapterRequest(name=arm, path=str(adapter)) if adapter else None
        response, = engine.infer([request], config, use_tqdm=False, adapter_request=adapter_request)
        if isinstance(response, BaseException):
            raise response
        choice, = response.choices
        need(choice.token_ids == [token for token in observations["tokens"] if token != engine.tokenizer.pad_token_id],
             "Swift decoded token IDs differ from native generator")
        status = disposition(observations["tokens"], observations["eos"], engine.tokenizer.pad_token_id, cap)
        need(isinstance(choice.message.content, str), "The native generator did not return text")
        return status, choice.message.content, observations["input_sha"]

    return pci, predict


def device_runtime(project, path):
    runtime = launch.read(path)
    evaluation_package_versions(runtime)
    runtime["model"] = Path(runtime["model"]).resolve(strict=True)
    need(runtime["model"].is_relative_to(project), "Model is outside the bound project")
    return runtime


def rank_worker(project, config, runtime_path, adapter_path, prompts_name, prompts_sha, run, world, model="internvl"):
    runtime = device_runtime(project, runtime_path)
    plan = read_prompts(project, prompts_name, prompts_sha, model)
    bound = adapter_bindings(project, runtime, adapter_path, False, model)
    rank = int(os.environ["SLURM_PROCID"])
    local = int(os.environ["SLURM_LOCALID"])
    step = os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"]
    need(launch.STEP.fullmatch(step) and int(os.environ["SLURM_NTASKS"]) == world and 0 <= rank < world
         and 0 <= local < 8, "Actual rank, world or step differs")
    rows = plan["prompts"][rank::world]
    directory = run / f"rank-{rank:04d}"
    directory.mkdir()
    pci, predict = native_provider(runtime, local, 8, model)
    for arm, (pin, adapter) in bound.items():
        need(pin == config[arm], "Checkpoint arm differs from the controller binding")
    paired = {}
    failed = None
    with (directory / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as sink:
        for arm in (arm for arm in ARMS if arm in bound):
            pin, adapter = bound[arm]
            for row in rows:
                key = row["question_id"]
                media = relative_file(project, row["media"]["path"])
                need(file_hash(media) == row["media"]["sha256"], "Frozen held-out image changed")
                value = dict(arm=arm, checkpoint_sha256=pin, plan_sha256=plan["plan_sha256"], question_id=key)
                if failed is None:
                    try:
                        status, answer, native_sha = predict(row["question"], media, arm, pin, adapter)
                        need(paired.setdefault(key, native_sha) == native_sha, "Arms see different native inputs")
                        value.update(status=status, answer=answer, input_sha256=native_sha)
                    except Exception as error:
                        failed = type(error).__name__
                        value.update(status="failed", failure=failed)
                else:
                    value.update(status="failed", failure=failed)
                sink.write(json.dumps(value, allow_nan=False, ensure_ascii=False) + "\n")
                sink.flush()
    emit(directory / "terminal.json", {"rank": rank, "host": socket.gethostname().split(".")[0], "pci": pci,
         "step": step, "assigned": len(rows), "predictions_sha256": file_hash(directory / "predictions.jsonl"),
         "fatal_generation_stop": failed})


def container_worker(project, runtime_path, adapters, prompts, prompts_sha, run, world, model="internvl"):
    runtime = evaluation_runtime(project, runtime_path)
    local = int(os.environ["SLURM_PROCID"])
    home = run / "cache" / str(local)
    home.mkdir(parents=True, exist_ok=True)
    env = dict(HOME=str(home), HF_HOME=str(home), MIOPEN_USER_DB_PATH=str(home), MIOPEN_CUSTOM_CACHE_DIR=str(home),
               PYTHONPATH=":".join(runtime["pythonpath"]), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1")
    args = ["python3", "-B", str(Path(__file__).resolve()), "rank", str(project), str(runtime_path), str(adapters),
            prompts, prompts_sha, str(run), str(world), model]
    binds = [f"{project}:{project}:ro", f"{run}:{run}:rw", "/opt/hyhal:/opt/hyhal:ro"]
    binds += [f"{host}:{guest}:ro" for host, guest in runtime["bind_ro"].items()]
    text = "set -e; source /opt/dtk/env.sh; exec " + shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *args])
    apptainer = str(runtime["apptainer"])
    os.execv(apptainer, [apptainer, "exec", "--rocm", "--no-home", "--bind", ",".join(binds),
                        str(runtime["container"]), "/bin/bash", "-c", text])


def recorded_success(step):
    deadline = monotonic() + 20
    while True:
        try:
            return launch.prior_accounting(step) == ("COMPLETED", "0:0")
        except ValueError:
            if monotonic() >= deadline:
                raise
            sleep(1)


def merge(project, run, plan, bound, world, nodes):
    arms = {arm: {} for arm in ARMS if arm in bound}
    hardware, receipts = set(), []
    for rank in range(world):
        directory = run / f"rank-{rank:04d}"
        record = launch.read(directory / "terminal.json")
        pred = directory / "predictions.jsonl"
        expected = {r["question_id"] for r in plan["prompts"][rank::world]}
        card = (record["host"], record["pci"])
        need(record["rank"] == rank and record["assigned"] == len(expected) and card not in hardware
             and file_hash(pred) == record["predictions_sha256"], "Rank predictions or physical DCU identity differs")
        hardware.add(card)
        receipts.append(record)
        matched = set()
        for line in pred.read_bytes().splitlines():
            value = json.loads(line)
            arm, key = value.pop("arm"), value["question_id"]
            need(arm in arms and key in expected and (arm, key) not in matched and key not in arms[arm]
                 and value["plan_sha256"] == plan["plan_sha256"] and value["checkpoint_sha256"] == bound[arm][0],
                 "Unassigned rank row, duplicate row or mismatched identity")
            matched.add((arm, key))
            arms[arm][key] = value
        need(matched == {(arm, key) for arm in arms for key in expected}, "Planned rank prediction rows are missing")
    need(dict(Counter(host for host, _ in hardware)) == {node: 8 for node in nodes}, "Found an unexpected per-node card count")
    step, = set(record["step"] for record in receipts)
    need(recorded_success(step), "Original evaluation Slurm step did not complete")
    manifest = {"schema": 1, "plan_sha256": plan["plan_sha256"], "arms": {}}
    for arm in arms:
        path = run / f"{arm}.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as sink:
            for row in plan["prompts"]:
                sink.write(json.dumps(arms[arm][row["question_id"]], allow_nan=False, ensure_ascii=False) + "\n")
        manifest["arms"][arm] = {"checkpoint_sha256": bound[arm][0],
                                 "prediction": binding(project, path.relative_to(project).as_posix())}
    emit(run / "predictions.json", manifest)
    emit(run / "terminal.json", {"step": step, "world": world, "cards": sorted(hardware), "ranks": receipts,
                                  "fatal_generation_stops": sum(row["fatal_generation_stop"] is not None for row in receipts),
                                  "gold_read_in_prediction_workers": False, "qualified_effect": False})


def controller(project, runtime_path, adapters, prompts, prompts_sha, run, parent, nodes, minutes, model="internvl"):
    need(not set(nodes) & user_held_nodes(launch.REPO), "The selected nodes include a live user reservation")
    need(set(nodes) <= set(scheduler("scontrol", "show", "hostnames", _parent_node_list(parent))), "Unowned nodes")
    runtime = evaluation_runtime(project, runtime_path)
    launch.validate_runtime_bytes(runtime, project)
    plan = read_prompts(project, prompts, prompts_sha, model)
    bound = adapter_bindings(project, runtime, adapters, True, model)
    world = len(nodes) * 8
    need(len(plan["prompts"]) >= world, "Production blind plan cannot leave ranks idle; select a smaller scope")
    run.mkdir()
    emit(run / "arms.json", {arm: binding[0] for arm, binding in bound.items()})
    command = ["srun", f"--jobid={parent}", f"--job-name=vlm-{model}-{run.name}", "--exact", "--immediate=60",
               f"--nodes={len(nodes)}", f"--ntasks={world}", "--ntasks-per-node=8", "--gres=dcu:8",
               "--mem=224000M", "--exclusive", "--kill-on-bad-exit=1", f"--time={minutes}", f"--nodelist={','.join(nodes)}",
               sys.executable, "-B", str(Path(__file__).resolve()), "container", str(project), str(runtime_path), str(adapters),
               prompts, prompts_sha, str(run), str(world), model]
    write_snapshot(run / "intent.json", {"command": command, "plan_sha256": plan["plan_sha256"]})
    subprocess.run(command, check=True)
    merge(project, run, plan, bound, world, nodes)


def main():
    if len(sys.argv) > 1 and sys.argv[1] in {"container", "rank"}:
        mode, project, runtime, adapters, prompts, prompts_sha, run, world, *selected = sys.argv[1:]
        args = (Path(project), Path(runtime), Path(adapters), prompts, prompts_sha, Path(run), int(world), *selected)
        if mode == "container":
            return container_worker(*args)
        return rank_worker(args[0], launch.read(args[5] / "arms.json"), *args[1:])
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare-prompts", "predict"):
        sub = commands.add_parser(action)
        sub.add_argument("--project", type=Path, required=True)
    sub = commands.choices["prepare-prompts"]
    for option in ("plan", "plan-sha256", "output"):
        sub.add_argument("--" + option, required=True)
    sub = commands.choices["predict"]
    for option in ("runtime", "adapters", "prompts", "prompts-sha256", "run", "parent"):
        sub.add_argument("--" + option, required=True)
    sub.add_argument("--minutes", type=int, default=60)
    sub.add_argument("--nodes", nargs="+", required=True)
    sub.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    if args.action == "prepare-prompts":
        shared(project)
        return prepare_prompts(project, args.plan, args.plan_sha256, relative_file(project, args.output, exists=False))
    run = relative_file(project, args.run, exists=False)
    need(len(args.nodes) in {1, 8, 16} and len(args.nodes) == len(set(args.nodes)) and all(launch.NODE.fullmatch(n) for n in args.nodes)
         and re.fullmatch(r"\d+", args.parent) and 1 <= args.minutes <= 1440 and re.fullmatch(r"[A-Za-z0-9-]{1,48}", run.name),
         "Expected one/eight/sixteen nodes, numeric parent and a safe unique run name")
    if not args.execute:
        print(json.dumps({"nodes": args.nodes, "ranks": len(args.nodes) * 8, "arms": ARMS,
                          "prompt_sha256": args.prompts_sha256, "output": str(run / "predictions.json"), "submitted": False}))
        return
    shared(project)
    return controller(project, relative_file(project, args.runtime), relative_file(project, args.adapters), args.prompts,
                      args.prompts_sha256, run, args.parent, args.nodes, args.minutes)


if __name__ == "__main__":
    main()
