"""Check text-only GSM8K supervision using the pinned native Gemma Swift template."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_gemma_gsm8k_sft import answer_number


def verify(bundle, model, receipt_sha256, config_sha256, max_length):
    import torch
    from swift.model import get_model_processor
    from swift.template import get_template

    if torch.cuda.device_count() or not os.environ.get("SLURM_STEP_ID", "").isdecimal():
        raise ValueError("Run this template verification in an actual zero-card Slurm step")
    if sha256((model / "config.json").read_bytes()).hexdigest() != config_sha256:
        raise ValueError("Gemma model configuration changed")
    raw = (bundle / "data/data.json").read_bytes()
    if sha256(raw).hexdigest() != receipt_sha256:
        raise ValueError("Frozen Swift receipt changed")
    receipt = json.loads(raw)
    _, processor = get_model_processor(str(model), load_model=False)
    template = get_template(template_type="gemma3_vision", processor=processor, max_length=max_length,
                            padding_free=False, truncation_strategy="raise")
    template.set_mode("train")
    tokenizer = getattr(processor, "tokenizer", processor)
    summary = {}
    for split, planned in receipt["rows"].items():
        rows = (bundle / f"data/{split}.jsonl").read_bytes()
        if sha256(rows).hexdigest() != receipt["jsonl_sha256"][split]:
            raise ValueError(f"Frozen split changed: {split}")
        result = Counter()
        for row in rows.splitlines():
            doc = json.loads(row)
            encoded = template.encode(doc)
            ids = encoded["input_ids"]
            labels = encoded["labels"]
            supervised = [value for value in labels if value != -100]
            if (len(ids) != len(labels) or not 0 < len(supervised) < len(ids) <= max_length
                    or any(label != -100 and label != token for label, token in zip(labels, ids))
                    or encoded.get("pixel_values") is not None):
                raise ValueError(f"Invalid text-only supervised token mask: {split}")
            original = answer_number(doc["messages"][1]["content"])
            decoded = tokenizer.decode(supervised, skip_special_tokens=True)
            if original is None or answer_number(decoded) != original:
                raise ValueError(f"Original numeric target lost in the native template: {split}")
            result["rows"] += 1
            result["supervised_tokens"] += len(supervised)
            result["longest_sequence"] = max(result["longest_sequence"], len(ids))
        if result["rows"] != planned:
            raise ValueError(f"Unexpected frozen item count: {split}")
        summary[split] = dict(result)
    return {"slurm_step": f"{os.environ['SLURM_JOB_ID']}.{os.environ['SLURM_STEP_ID']}",
            "training_receipt_sha256": receipt_sha256, "native_template": type(template).__name__,
            "splits": summary, "native_max_length": max_length, "weights_loaded": False, "accelerators": 0}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--max-length", required=True, type=int)
    args = parser.parse_args()
    result = verify(args.bundle.resolve(strict=True), args.model.resolve(strict=True),
                    args.receipt_sha256, args.config_sha256, args.max_length)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
