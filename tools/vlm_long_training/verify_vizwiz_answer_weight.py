"""Verify the native Swift response weights using actual frozen VizWiz inputs on CPU."""

from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
from inspect import getsource, isclass, signature
from itertools import zip_longest
import json
import os
from pathlib import Path


def sample_pairs(original, weighted):
    from vizwiz_answer_weight_data import PREFIXES

    examples = {}
    with ExitStack() as context:
        raw = context.enter_context(original.open(encoding="utf-8"))
        prepared = context.enter_context(weighted.open(encoding="utf-8"))
        for rows in zip_longest(raw, prepared):
            before, after = map(json.loads, rows)
            user, assistant = before["messages"]
            change = after["messages"][1].get("loss_scale")
            if change == 1.5:
                kind = "weighted_answerable"
            elif user["content"].startswith(PREFIXES):
                kind = "classification_" + assistant["content"]
            elif assistant["content"] == "unanswerable":
                kind = "unweighted_unanswerable"
            else:
                raise ValueError("An original direct answerable row did not receive its weight")
            examples.setdefault(kind, (before, after))
            if len(examples) == 4:
                break
    if len(examples) != 4:
        raise ValueError("The original run must contain both answerability classes and both prompt types")
    return examples


def prove(original, weighted, model):
    import torch
    from swift.arguments.base_args import template_args
    from swift.model import get_model_processor
    from swift.template import get_template
    from swift.trainers.seq2seq_trainer import Seq2SeqTrainer

    _, processor = get_model_processor(str(model), load_model=False)
    template = get_template(template_type="gemma3_vision", processor=processor, max_length=512,
                            padding_free=False, is_binary_loss_scale=False)
    template.set_mode("train")
    records = {}
    encoded = []
    def as_list(values):
        return values.tolist() if hasattr(values, "tolist") else list(values)

    for kind, (before, after) in sample_pairs(original, weighted).items():
        a, b = template.encode(before), template.encode(after)
        if as_list(a["input_ids"]) != as_list(b["input_ids"]) or as_list(a["labels"]) != as_list(b["labels"]):
            raise ValueError("The loss experiment changed a native input or label ID")
        lhs, rhs, labels = map(as_list, (a["loss_scale"], b["loss_scale"], a["labels"]))
        if any(x != y and (x != 1.0 or y != 1.5 or label == -100)
               for x, y, label in zip(lhs, rhs, labels, strict=True)):
            raise ValueError("A prompt, image, or nontarget value gained a weight")
        tokens = rhs.count(1.5)
        if bool(tokens) != (kind == "weighted_answerable"):
            raise ValueError("The deployed template did not retain the intended single weight")
        encoded.append(b)
        records[kind] = dict(weighted_tokens=tokens, encoded_tokens=len(rhs), same_input_and_labels=True)
    batch = template.data_collator(encoded)
    if (batch["loss_scale"].shape != batch["labels"].shape or int((batch["loss_scale"] == 1.5).sum()) !=
            records["weighted_answerable"]["weighted_tokens"]):
        raise ValueError("The actual Swift collator did not propagate the response weights")
    argument_classes = (value for value in vars(template_args).values()
                        if isclass(value) and value.__module__ == template_args.__name__)
    if not any("is_binary_loss_scale" in signature(cls).parameters for cls in argument_classes):
        raise ValueError("The reviewed Swift CLI cannot request non-binary loss weights")
    source = getsource(Seq2SeqTrainer.compute_loss)
    if not all(fragment in source for fragment in ("inputs.pop('loss_scale', None)",
                   "outputs.loss = outputs.loss * loss_scale", "outputs.loss.sum() / num_items_in_batch")):
        raise ValueError("The deployed trainer does not apply the reviewed token loss weights")
    return dict(native_template=type(template).__name__, records=records, native_collator_weighted=True,
                native_trainer_method_sha256=sha256(source.encode()).hexdigest(), executed_optimizer_step=False,
                torch=torch.__version__, hip=torch.version.hip,
                slurm_step=os.environ.get("SLURM_JOB_ID", "") + "." + os.environ.get("SLURM_STEP_ID", ""))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("original", "weighted", "model", "result"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if os.environ.get("SLURM_GPUS_ON_NODE") not in {None, "", "0"} or any(
            os.environ.get(key) not in {None, "", "-1"} for key in
            ("SLURM_STEP_GPUS", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")):
        raise ValueError("Sampling and native encoding are CPU-only in this proof")
    result = prove(args.original, args.weighted, args.model)
    with args.result.open("x", encoding="utf-8") as sink:
        json.dump(result, sink, allow_nan=False)
        sink.write("\n")


if __name__ == "__main__":
    main()
