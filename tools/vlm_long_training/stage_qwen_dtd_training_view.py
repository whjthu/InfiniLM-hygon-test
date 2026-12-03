"""Build a DTD train/development-only input view and check the actual Swift Qwen template."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from dtd_texture_contract import COUNTS, PIN, RELEASE, SCHEMA, fingerprint, jsonl, labels, pin, read, unique, vocabulary_prompt, write


def contained(root, path):
    target = (root / path).resolve(strict=True)
    if not target.is_relative_to(root) or target == root:
        raise ValueError("Data or model path leaves its exact shared scope")
    return target


def create(project, prepared, prepared_sha, output):
    original = read(pin(prepared / "input-receipt.json", prepared_sha))
    if (original["schema"] != SCHEMA or original["publisher_receipt_sha256"] != PIN or original["rows"] != COUNTS
            or original["gold_read"] is not False or original["formal_training_authorized"] is not False):
        raise ValueError("Expected the frozen research-only DTD prepared output")
    vocab = original["vocabulary"]
    allowed = frozenset(vocab)
    exact_prompt = vocabulary_prompt(vocab)
    seen = set()
    counts, files, sampled, linked = {}, {}, {}, 0
    release_media = project / "datasets/multimodal-releases" / RELEASE / "images"
    if output.exists():
        raise ValueError("The supervised-only view already exists")
    with TemporaryDirectory(dir=output.parent, prefix=".dtd-train-only-") as temp:
        stage = Path(temp) / "view"
        storage = stage / "media"
        storage.mkdir(parents=True, mode=0o700)
        for split in ("train", "dev"):
            filename = split + ".jsonl"
            source = pin(prepared / filename, original["files"][filename])
            frozen = unique(jsonl(source))
            if len(frozen) != COUNTS[split] or seen.intersection(frozen):
                raise ValueError("Train or development split duplicates or loses cases")
            seen.update(frozen)
            view, by_cardinality = [], {False: [], True: []}
            for ident, row in frozen.items():
                source_image = contained(release_media, ident + ".jpg")
                docs = row["messages"]
                if (set(row) != {"id", "images", "messages"} or row["images"] != [str(source_image)]
                        or len(docs) != 2 or docs[0] != {"role": "user", "content": exact_prompt}
                        or docs[1]["role"] != "assistant"):
                    raise ValueError("Unreviewed prompt, asset path, or supervision in the training view")
                target = labels(json.loads(docs[1]["content"]), allowed)
                link = storage / source_image.name
                pin(source_image, ident)
                try:
                    os.link(source_image, link, follow_symlinks=False)
                    linked += 1
                except OSError:
                    with source_image.open("rb") as f, link.open("xb") as w:
                        shutil.copyfileobj(f, w)
                    pin(link, ident)
                by_cardinality[len(target) > 1].append(ident)
                view.append({**row, "images": [str(output / "media" / source_image.name)]})
            if (sum(len(items) for items in by_cardinality.values()) != COUNTS[split]
                    or len(by_cardinality[True]) != original["joint_attribute_photos"][split]):
                raise ValueError("Frozen single/multiple-positive label counts differ")
            if min(map(len, by_cardinality.values())) < 2:
                raise ValueError("The native sample needs at least two images of each label cardinality")
            sampled[split] = sorted(by_cardinality[False])[:2] + sorted(by_cardinality[True])[:2]
            counts[split] = {"rows": len(frozen), "multi_label_rows": len(by_cardinality[True])}
            write(stage / filename, view)
            files[filename] = fingerprint(stage / filename)
        if len(list(storage.iterdir())) != COUNTS["train"] + COUNTS["dev"]:
            raise ValueError("Training media is not exactly the two supervised splits")
        info = {"schema": "codebench.dtd-supervised-view/v1", "prepared_sha256": prepared_sha,
                "publisher_receipt_sha256": PIN, "input_files": files, "counts": counts, "sample_ids": sampled,
                "media_count": len(seen), "hard_linked": linked, "read_gold": False, "read_test_inputs": False,
                "individual_photo_rights_verified": False, "formal_training_authorized": False}
        write(stage / "receipt.json", [info])
        stage.rename(output)
    return info


def template_check(project, view, receipt_sha, model, model_config_sha):
    import torch
    from swift.model import get_model_processor
    from swift.template import get_template

    if torch.cuda.device_count() or not os.environ.get("SLURM_STEP_ID", "").isdecimal():
        raise ValueError("Template qualification must have zero visible DCUs in an exact Slurm step")
    release = project / "datasets/multimodal-releases" / RELEASE
    if any((release / name).exists() for name in ("gold.private.jsonl", "archive-index.private.jsonl", "test.jsonl")):
        raise ValueError("Training template container must not mount private or blind source files")
    receipt = read(pin(view / "receipt.json", receipt_sha))
    pin(model / "config.json", model_config_sha)
    with torch.device("meta"):
        dummy, processor = get_model_processor(str(model), model_type="qwen3_vl", return_dummy_model=True,
                                               download_model=False, attn_impl="sdpa", torch_dtype=torch.bfloat16)
    if dummy is None or any(not parameter.is_meta for parameter in dummy.parameters()):
        raise ValueError("Expected the original configuration with all parameters on meta")
    template = get_template(processor, template_type="qwen3_vl", max_length=4096, max_pixels=262144,
                            padding_side="right", padding_free=False, truncation_strategy="raise")
    template.dummy_model = dummy
    template.set_mode("train")
    observed = []
    for split in ("train", "dev"):
        name = split + ".jsonl"
        examples = unique(jsonl(pin(view / name, receipt["input_files"][name])))
        ids = receipt["sample_ids"][split]
        if len(ids) != 4 or len(set(ids)) != 4:
            raise ValueError("Expected exactly four fixed template samples per split")
        for key in ids:
            row = examples[key]
            path = contained(view / "media", key + ".jpg")
            if row["images"] != [str(path)]:
                raise ValueError("Template sample points outside supervised-only media")
            pin(path, key)
            batch = template.data_collator([template.encode(row)])
            mask, input_ids = batch["labels"], batch["input_ids"]
            grid = batch["image_grid_thw"]
            pixels = batch["pixel_values"]
            words = int((mask != -100).sum())
            if (list(grid.shape) != [1, 3] or not bool((grid > 0).all()) or mask.shape != input_ids.shape
                    or not 0 < words < input_ids.shape[-1] <= 4096 or not pixels.numel() or not bool(torch.isfinite(pixels).all())):
                raise ValueError("Actual image grid or Qwen assistant supervision differs")
            observed.append({"split": split, "id": key, "token_count": int(input_ids.size(-1)),
                             "supervised_tokens": words, "attribute_count": len(json.loads(row["messages"][1]["content"]))})
    return {"step": os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"], "receipt_sha256": receipt_sha,
            "samples": observed, "model_weight_loads": 0, "optimizer_updates": 0, "test_inputs_read": False,
            "gold_read": False, "actual_native_template": "qwen3_vl"}


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    stage = sub.add_parser("stage")
    stage.add_argument("project", type=Path)
    stage.add_argument("prepared", type=Path)
    stage.add_argument("output", type=Path)
    stage.add_argument("--prepared-sha", required=True)
    native = sub.add_parser("template-check")
    for name in ("project", "view", "model", "output"):
        native.add_argument(name, type=Path)
    native.add_argument("--receipt-sha", required=True)
    native.add_argument("--model-config-sha", required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    destination = args.output.resolve()
    if destination == project or not destination.is_relative_to(project):
        raise ValueError("New output must stay inside the shared project")
    if args.action == "stage":
        data = create(project, contained(project, args.prepared), args.prepared_sha, destination)
        print(json.dumps({"scope": "train_and_dev_only", "rows": data["counts"],
                          "receipt_sha256": fingerprint(destination / "receipt.json")}, sort_keys=True))
    else:
        report = template_check(project, contained(project, args.view), args.receipt_sha,
                                contained(project, args.model), args.model_config_sha)
        write(destination, [report])
        print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
