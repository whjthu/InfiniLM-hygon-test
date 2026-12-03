"""Audit original MiniCPM three-image inputs and constrain paired evaluation to A/B."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import os
import re


PROMPT = ("Reference photo: <image>\nCandidate A: <image>\nCandidate B: <image>\n"
          "Which candidate shows the same species as the reference? Reply only A or B.")
ARM = "gbif_species_retrieval"
CHOICES = ("A", "B")
SOURCE_RECEIPT = "9d165f50a5afc3cd508a4012d4a4dc389a0b7a75851442f7e8961dcbe3fed5c8"
RETRIEVAL_RECEIPT = "49e30af34edadfc61c82d8f0cff4fcc95400759b6e6d5a95f221da318ffd9573"


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def pinned(path, expected):
    if not re.fullmatch(r"[a-f0-9]{64}", expected) or digest(path) != expected:
        raise ValueError(f"Different content at {path.name}")
    return path


def answer_ids(tokenizer):
    ids = []
    for answer in CHOICES:
        token = tokenizer.encode(answer, add_special_tokens=False)
        if (len(token) != 1 or token[0] in tokenizer.all_special_ids
                or tokenizer.decode(token, skip_special_tokens=False).strip() != answer):
            raise ValueError("A and B must each have exactly one distinct ordinary native token")
        ids.append(token[0])
    if ids[0] == ids[1]:
        raise ValueError("Candidate tokens collide")
    return tuple(ids)


def input_row(row, *, supervised):
    if not isinstance(row["id"], str) or not re.fullmatch(r"[a-f0-9]{64}", row["id"]):
        raise ValueError("Invalid stable triplet identity")
    images = list(map(Path, row["images"]))
    messages = row["messages"]
    if (len(images) != 3 or len(set(images)) != 3 or not all(path.is_absolute() for path in images)
            or len(messages) != 1 + int(supervised) or messages[0] != {"role": "user", "content": PROMPT}):
        raise ValueError("The native input needs exactly one reference and two unique candidate photos")
    if supervised and (messages[1].get("role") != "assistant" or messages[1].get("content") not in CHOICES):
        raise ValueError("Expected one correct candidate letter")
    return {"images": [str(image) for image in images], "messages": messages}


def selected_scores(values):
    from math import exp, isfinite, log

    a, b = values
    if not isfinite(a) or not isfinite(b) or a == b:
        raise ValueError("Missing, non-finite or tied A/B scores")
    shift = max(a, b)
    denominator = log(exp(a - shift) + exp(b - shift))
    return CHOICES[int(b > a)], [a - shift - denominator, b - shift - denominator]


def pixel_fingerprint(value, torch):
    result = sha256()
    def append(item):
        if isinstance(item, torch.Tensor):
            item = item.detach().cpu().contiguous()
            if item.numel() == 0 or not bool(torch.isfinite(item).all()):
                raise ValueError("Native visual tensor is missing or non-finite")
            result.update(json.dumps([str(item.dtype), list(item.shape)]).encode())
            result.update(item.view(torch.uint8).numpy().tobytes())
            return 1
        if not isinstance(item, (list, tuple)) or not item:
            raise ValueError("Unexpected native MiniCPM visual tensor structure")
        result.update(str(len(item)).encode())
        return sum(append(child) for child in item)
    count = append(value)
    return result.hexdigest(), count


def encode_audit(template, row, tokens, torch, *, supervised):
    batch = template.data_collator([template.encode(input_row(row, supervised=supervised))])
    ids = batch["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1 or not 1 <= ids.shape[1] <= 4096:
        raise ValueError("Original template did not retain the full three-image token window")
    coverage = batch.get("attention_mask")
    if coverage is not None and (coverage.shape != ids.shape or not bool(coverage.all())):
        raise ValueError("Unexpected truncation or padding in the one-sample canary")
    label = batch.get("labels")
    if supervised:
        expected = tokens[CHOICES.index(row["messages"][1]["content"])]
        if label is None or label.shape != ids.shape or not bool((label == expected).any()):
            raise ValueError("Trainable A/B token is missing from the assistant mask")
    elif label is not None:
        raise ValueError("Answer labels must not be collated during paired inference")
    visual, count = pixel_fingerprint(batch["pixel_values"], torch)
    return {"tokens": ids.shape[-1], "visual_sha256": visual, "visual_tensors": count}


def processor_canary(model_home, examples):
    import torch
    from swift.model import get_model_processor
    from swift.template import get_template

    if torch.cuda.device_count() != 0:
        raise ValueError("Three-image processor canary requires a zero-device container")
    model, processor = get_model_processor(str(model_home), model_type="minicpmv4_6", load_model=False,
                                           download_model=False, device_map="cpu", attn_impl="sdpa",
                                           torch_dtype=torch.bfloat16)
    if model is not None or processor.model_meta.template != "minicpmv4_6":
        raise ValueError("Unexpected model load or template")
    template = get_template(processor, template_type="minicpmv4_6", max_length=4096, max_pixels=262144,
                            padding_side="right", padding_free=False, truncation_strategy="raise")
    template.set_mode("train")
    token_ids = answer_ids(template.tokenizer)
    records = []
    for row in examples:
        expected = encode_audit(template, row, token_ids, torch, supervised=True)
        swapped = dict(row, images=[row["images"][0], row["images"][2], row["images"][1]])
        swapped["messages"] = [row["messages"][0], {"role": "assistant",
                               "content": CHOICES[1 - CHOICES.index(row["messages"][1]["content"])]}]
        alternate = encode_audit(template, swapped, token_ids, torch, supervised=True)
        if expected["visual_sha256"] == alternate["visual_sha256"]:
            raise ValueError("The native processor did not preserve candidate order")
        records.append({"id": row["id"], "original": expected, "swapped": alternate})
    return {"model_loaded": False, "rows": records, "token_ids": dict(zip(CHOICES, token_ids, strict=True)), "dcu": 0}


def constrained_runner(model_home, checkpoint):
    import torch
    from swift.infer_engine import AdapterRequest, InferRequest, RequestConfig, TransformersEngine
    from swift.model import get_model_processor
    from swift.template import get_template
    from transformers import LogitsProcessorList

    if (not os.environ.get("SLURM_STEP_ID", "").isdecimal() or torch.version.cuda
            or not torch.version.hip or torch.cuda.device_count() != 1):
        raise ValueError("The constrained comparison requires one admitted native DCU")
    model, processor = get_model_processor(str(model_home), model_type="minicpmv4_6", load_model=True,
                                           download_model=False, device_map={"": 0}, attn_impl="sdpa",
                                           torch_dtype=torch.bfloat16)
    if model is None or getattr(model, "peft_config", {}) or processor.model_meta.template != "minicpmv4_6":
        raise ValueError("The A/B engine must begin from the original unadapted MiniCPM")
    model.eval().requires_grad_(False)
    template = get_template(processor, template_type="minicpmv4_6", max_length=4096, max_pixels=262144,
                            padding_side="right", padding_free=False, truncation_strategy="raise")
    engine = TransformersEngine(model, template=template, max_batch_size=1)
    config = RequestConfig(max_tokens=1, temperature=0, num_beams=1, n=1, stream=False,
                           return_details=True, stop=[])
    tokens = answer_ids(engine.tokenizer)
    generate, collate = template.generate, template.data_collator
    record = {}
    active_arm = "base"

    def audited_collate(*args, **kwargs):
        batch = collate(*args, **kwargs)
        ids = batch["input_ids"]
        if (record or batch.get("labels") is not None or ids.ndim != 2 or ids.shape[0] != 1
                or not 1 <= ids.shape[1] <= 4096):
            raise ValueError("Expected an answer-free one-sample native input")
        record["visual_sha256"], _ = pixel_fingerprint(batch["pixel_values"], torch)
        record["token_sha256"] = sha256(ids.detach().cpu().numpy().tobytes()).hexdigest()
        return batch

    class RestrictAB:
        def __call__(self, input_ids, scores):
            if scores.ndim != 2 or scores.shape[0] != 1 or "winner" in record:
                raise ValueError("Exactly one next-token decision is required")
            allowed = torch.tensor(tokens, device=scores.device)
            comparable = scores.index_select(-1, allowed)
            record["winner"], record["conditional_logp"] = selected_scores(comparable[0].float().tolist())
            return torch.full_like(scores, -float("inf")).index_copy_(-1, allowed, comparable)

    def audited_generate(*args, **kwargs):
        decode = kwargs["generation_config"]
        if decode.do_sample or decode.num_beams != 1 or decode.max_new_tokens != 1:
            raise ValueError("Unmatched one-token A/B configuration")
        if active_arm == "base":
            if engine.model is not model or kwargs.get("adapter_names"):
                raise ValueError("The base arm has a loaded adapter")
        elif kwargs.get("adapter_names") != [ARM] or engine.model.get_base_model() is not model:
            raise ValueError("Actual generator did not select the adapted native arm")
        if kwargs.get("logits_processor"):
            raise ValueError("Unexpected extra explicit logits processor")
        kwargs["logits_processor"] = LogitsProcessorList([RestrictAB()])
        return generate(*args, **kwargs)

    template.data_collator, template.generate = audited_collate, audited_generate

    def predict(row, arm):
        nonlocal active_arm
        if arm not in {"base", "adapter"} or (arm == "base" and active_arm == "adapter"):
            raise ValueError("Run all identical base inputs first, then the completed adapter inputs")
        active_arm = arm
        record.clear()
        inputs = input_row(row, supervised=False)
        request = InferRequest(**inputs)
        adapted = AdapterRequest(name=ARM, path=str(checkpoint)) if arm == "adapter" else None
        with torch.inference_mode():
            response, = engine.infer([request], config, use_tqdm=False, adapter_request=adapted)
        if isinstance(response, BaseException):
            raise response
        choice, = response.choices
        expected = tokens[CHOICES.index(record["winner"])]
        if choice.token_ids != [expected] or choice.message.content.strip() != record["winner"]:
            raise ValueError("Generated answer did not follow the actual constrained logits")
        return record.copy()

    return predict


def cpu_cli(args):
    receipt = json.loads(pinned(args.receipt, args.receipt_sha).read_bytes())
    if receipt.get("source_receipt_sha256") != SOURCE_RECEIPT or receipt.get("evaluation_receipt_sha256") != RETRIEVAL_RECEIPT:
        raise ValueError("Unexpected original train or independent dev release")
    train = pinned(args.receipt.parent / "train.jsonl", receipt["output_sha256"]["train"])
    selected = defaultdict(list)
    with train.open(encoding="utf-8") as handle:
        for row in map(json.loads, handle):
            answer = row["messages"][1]["content"]
            if answer in CHOICES and len(selected[answer]) < 2:
                selected[answer].append(row)
            if all(len(selected[value]) == 2 for value in CHOICES):
                break
    if not all(len(selected[value]) == 2 for value in CHOICES):
        raise ValueError("The training fixture requires four real rows balanced by answer")
    if not os.environ.get("SLURM_STEP_ID", "").isdecimal():
        raise ValueError("Processor canary must use a numbered CPU-only step")
    output = processor_canary(args.model, [row for value in CHOICES for row in selected[value]])
    print(json.dumps(output, allow_nan=False, sort_keys=True))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--receipt-sha", required=True)
    cpu_cli(parser.parse_args())


if __name__ == "__main__":
    main()
