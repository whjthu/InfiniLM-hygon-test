"""Produce the original EuroSAT scorer's normalized, answer-free Qwen likelihoods."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path

from score_eurosat_hierarchy_pair import ARMS, LETTERS, load, write


def digest_file(path):
    value = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def child(project, relative):
    path = (project / relative).resolve(strict=True)
    if not path.is_relative_to(project):
        raise ValueError("Input leaves the shared project")
    return path


def letter_ids(processor):
    tokenizer = processor.tokenizer
    encoding = [tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
    if any(len(ids) != 1 or ids[0] in tokenizer.all_special_ids or tokenizer.decode(ids).strip() != key
           for key, ids in zip(LETTERS, encoding, strict=True)):
        raise ValueError("Every answer letter must map to one ordinary token")
    ids = [ids[0] for ids in encoding]
    if len(set(ids)) != len(LETTERS):
        raise ValueError("Answer letter tokens collide")
    return ids


def encode(project, processor, row):
    import torch
    from PIL import Image

    with Image.open(BytesIO(load(child(project, row["image"]), row["image_sha256"]))) as image:
        rgb = image.convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["prompt"]}]}]
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[rendered], images=[rgb], return_tensors="pt")
    inputs.pop("token_type_ids", None)
    if (inputs["input_ids"].ndim != 2 or inputs["input_ids"].size(0) != 1
            or not 1 <= inputs["input_ids"].size(-1) <= 4096 or not bool(inputs["attention_mask"].all())
            or inputs.get("pixel_values") is None or tuple(inputs["image_grid_thw"].shape) != (1, 3)):
        raise ValueError("Native processor dropped or truncated the single-image input")
    pin = sha256()
    for key, tensor in sorted(inputs.items()):
        pin.update(json.dumps([key, str(tensor.dtype), list(tensor.shape)]).encode())
        pin.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return inputs, pin.hexdigest()


def verify_members(folder, members):
    for name, pin in members.items():
        if digest_file(child(folder, name)) != pin:
            raise ValueError(f"Checkpoint member changed: {name}")


def config_inputs(project, runtime):
    from transformers import AutoProcessor

    if any(version(pkg) != expected for pkg, expected in runtime["packages"].items()):
        raise ValueError("Native runtime package identity differs")
    base = child(project, runtime["model"])
    processor = AutoProcessor.from_pretrained(str(base), local_files_only=True, max_pixels=262144)
    return base, processor, letter_ids(processor)


def bind_adapter(project, peft_model, arm, info):
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    adapter = child(project, info["checkpoint"])
    original = child(project, info["training_run"])
    submission = json.loads(load(original / "submission.json", info["submission_sha256"]))
    result = json.loads(load(original / "train-result.json", info["result_sha256"]))
    state = json.loads(load(adapter / "trainer_state.json", info["members"]["trainer_state.json"]))
    if ((submission["step"], result["slurm"], result["step"], state["global_step"]) !=
            (info["step"], info["step"], 512, 512) or Path(result["checkpoint"]).resolve(strict=True) != adapter):
        raise ValueError("Adapter does not match the two frozen original outputs")
    verify_members(adapter, info["members"])
    original_state = load_file(str(adapter / "adapter_model.safetensors"), device="cpu")
    loaded = get_peft_model_state_dict(peft_model, adapter_name=arm, save_embedding_layers=False)
    if (original_state.keys() != loaded.keys()
            or any(not torch.equal(value.to(dtype=torch.float32), loaded[key].detach().cpu().to(dtype=torch.float32))
                   for key, value in original_state.items())):
        raise ValueError(f"Loaded LoRA values differ from the original {arm} adapter")


def score_case(model, inputs, ids, arm):
    import torch

    with torch.inference_mode():
        if arm == "base":
            with model.disable_adapter():
                logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
        else:
            model.set_adapter(arm)
            model.requires_grad_(False)
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
        if tuple(logits.shape[:2]) != (1, 1):
            raise ValueError("Expected one final-position native distribution")
        candidates = logits[0, 0].float().index_select(0, ids)
        if not torch.isfinite(candidates).all() or int((candidates == candidates.max()).sum()) != 1:
            raise ValueError("Native distribution is nonfinite or has a top tie")
        return torch.log_softmax(candidates, dim=0).cpu().tolist()


def execute(project, plan, runtime, scope, output, development_receipt, development_prompts, holdout_prompts):
    import torch
    from peft import PeftModel
    from transformers import Qwen3VLForConditionalGeneration

    if (torch.version.hip != runtime["hip"] or torch.version.cuda or torch.cuda.device_count() != 1
            or os.environ.get("SLURM_JOB_ID") != scope["parent"] or not os.environ.get("SLURM_STEP_ID", "").isdecimal()):
        raise ValueError("The worker requires the exact admitted native one-DCU step")
    release = project / plan["release"]
    if any((release / name).exists() for name in ("gold.private.jsonl", "assets.private.jsonl", "test.jsonl")):
        raise ValueError("The private data files must be absent from the prediction container")
    model_root, processor, letters = config_inputs(project, runtime)
    verify_members(model_root, runtime["model_files"])
    base = Qwen3VLForConditionalGeneration.from_pretrained(str(model_root), local_files_only=True,
                                                           attn_implementation="sdpa",
                                                           torch_dtype=torch.bfloat16, device_map={"": 0})
    if base.config._attn_implementation != "sdpa":
        raise ValueError("Expected the native BF16 SDPA path")
    flat = child(project, scope["adapters"]["flat"]["checkpoint"])
    hierarchy = child(project, scope["adapters"]["hierarchy"]["checkpoint"])
    for arm, path in (("flat", flat), ("hierarchy", hierarchy)):
        verify_members(path, scope["adapters"][arm]["members"])
    model = PeftModel.from_pretrained(base, str(flat), adapter_name="flat", is_trainable=False)
    model.load_adapter(str(hierarchy), adapter_name="hierarchy", is_trainable=False)
    model.eval().requires_grad_(False)
    for arm in ARMS:
        bind_adapter(project, model, arm, scope["adapters"][arm])
    ids = torch.tensor(letters, device="cuda:0")
    base_pin = sha256(json.dumps(runtime["model_files"], sort_keys=True).encode()).hexdigest()
    pins = {"base": base_pin, **{arm: scope["adapters"][arm]["members"]["adapter_model.safetensors"] for arm in ARMS}}
    output.mkdir(mode=0o700)
    probe = json.loads(load(development_receipt, scope["development_receipt_sha256"]))
    if (probe["gold_read"] is not False or probe["model_loads"] != 0 or probe["token_ids"] != letters
            or probe["rows"] != 4 or len(probe["tensor_identities"]) != 4):
        raise ValueError("The four native inputs must match the independent CPU processor receipt")
    expected = {entry["id"]: entry["input_sha256"] for entry in probe["tensor_identities"]}
    development = load_prompts(development_prompts, scope["development_prompts_sha256"], 4)
    if {entry["id"] for entry in development} != expected.keys():
        raise ValueError("The native development fixture IDs differ from the CPU receipt")
    counts = predict_rows(project, plan, scope, output / "development", development,
                          scope["development_prompts_sha256"], processor, model, ids, pins, expected)
    if any(count != 4 for count in counts.values()):
        raise ValueError("At least one real development forward failed; the blind inputs were not opened")
    prompts = load_prompts(holdout_prompts, scope["prompts_sha256"], plan["rows"])
    if expected.keys() & {entry["id"] for entry in prompts}:
        raise ValueError("A development input appeared in the blind fixture")
    heldout = predict_rows(project, plan, scope, output / "holdout", prompts, scope["prompts_sha256"],
                           processor, model, ids, pins)
    write(output / "native-receipt.json", dict(step=os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"],
          prompts_sha256=scope["prompts_sha256"], rows=len(prompts), successful=heldout, development=counts,
          letter_token_ids=letters, base_prediction_sha256=digest_file(output / "holdout" / "base.jsonl"),
          development_prediction_sha256=digest_file(output / "development" / "predictions.json"),
          holdout_prediction_sha256=digest_file(output / "holdout" / "predictions.json"),
          model_loads=1, gold_read=False))


def predict_rows(project, plan, scope, output, prompts, prompts_pin, processor, model, ids, pins, expected=None):
    import torch
    from contextlib import ExitStack

    output.mkdir(mode=0o700)
    counts = dict.fromkeys(pins, 0)
    with ExitStack() as stack:
        writers = {arm: stack.enter_context((output / f"{arm}.jsonl").open("x", encoding="utf8")) for arm in pins}
        for row in prompts:
            prepared, failure = None, None
            try:
                cpu, pin = encode(project, processor, row)
                if expected is not None and expected[row["id"]] != pin:
                    raise ValueError("Development tensor differs from the independent native CPU receipt")
                prepared = {k: v.to(device="cuda:0", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
                            for k, v in cpu.items()}
            except (OSError, ValueError, RuntimeError) as error:
                failure = type(error).__name__
            for arm, writer in writers.items():
                record = dict(id=row["id"], adapter_sha256=pins[arm])
                try:
                    if failure:
                        record.update(status="failed", error_type=failure)
                    else:
                        values = score_case(model, prepared, ids, arm)
                        record.update(status="ok", input_sha256=pin, conditional_logp=values)
                        counts[arm] += 1
                except (OSError, ValueError, RuntimeError) as error:
                    record.update(status="failed", error_type=type(error).__name__)
                writer.write(json.dumps(record, allow_nan=False) + "\n")
                writer.flush()
    arms = {}
    for arm in ARMS:
        path = output / f"{arm}.jsonl"
        arms[arm] = dict(path=path.relative_to(project).as_posix(), sha256=digest_file(path),
                         adapter_sha256=pins[arm], training_run=scope["adapters"][arm]["training_run"], actual_updates=512)
    write(output / "predictions.json", dict(prompts_sha256=prompts_pin, arms=arms, gold_read=False,
                                            base_model_sha256=pins["base"], training_recipe=plan["training_recipe"]))
    return counts


def load_prompts(path, pin, rows):
    prompts = json.loads(load(path, pin))["prompts"]
    if len(prompts) != rows or len({row["id"] for row in prompts}) != rows:
        raise ValueError("Unexpected or repeated prompts in the frozen prediction scope")
    return prompts


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("processor-check", "predict"))
    for name in ("project", "plan", "runtime", "scope", "prompts", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--development-prompts", type=Path)
    parser.add_argument("--development-receipt", type=Path)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    scope = json.loads(args.scope.read_bytes())
    plan = json.loads(load(args.plan, scope["plan_sha256"]))
    runtime = json.loads(load(args.runtime, scope["runtime_sha256"]))
    if args.action == "processor-check":
        if scope["request_kind"] != "development_processor_only" or not 1 <= scope["rows"] <= 4:
            raise ValueError("Processor-only check is bounded to the non-blind development fixture")
        prompts = load_prompts(args.prompts, scope["prompts_sha256"], scope["rows"])
        _, processor, labels = config_inputs(project, runtime)
        tensors = [dict(id=row["id"], input_sha256=encode(project, processor, row)[1]) for row in prompts]
        write(args.output, dict(rows=len(prompts), token_ids=labels, tensor_identities=tensors, model_loads=0, gold_read=False))
    else:
        if (scope["request_kind"] != "development_then_full_closed10_holdout" or scope["rows"] != plan["rows"]
                or args.development_prompts is None or args.development_receipt is None):
            raise ValueError("Require the original full holdout and a separately bound development fixture")
        execute(project, plan, runtime, scope, args.output, args.development_receipt,
                args.development_prompts, args.prompts)


if __name__ == "__main__":
    main()
