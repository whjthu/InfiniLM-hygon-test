"""Exercise both matched HierText OCR inputs on the native Qwen Swift template."""

from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory


PROMPTS = {
    "context": "<image>\n<image>\nTranscribe the text in the second image exactly. Use the first as context. Output only the text.",
    "crop": "<image>\nTranscribe the text in the crop exactly. Output only the text.",
}


def digest(path):
    checksum = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def example(row, arm):
    images = row["images"] if arm == "context" else row["images"][1:]
    return {"images": images, "messages": [
        {"role": "user", "content": PROMPTS[arm]}, row["messages"][1],
    ]}


def sample(project, release, expected, views, legacy_photos, legacy_crops):
    receipt = release / "receipt.json"
    if digest(receipt) != expected:
        raise ValueError("Frozen HierText v2 release changed")
    metadata = json.loads(receipt.read_bytes())
    chosen = {}
    counts = {}
    seen = set()
    photos = {}
    for split in ("train", "dev"):
        path = release / f"{split}.jsonl"
        if digest(path) != metadata["outputs"][path.name]["sha256"]:
            raise ValueError("Supervised file differs from the published receipt")
        per_photo = {}
        rows = 0
        pair = sha256()
        with ExitStack() as stack:
            source = stack.enter_context(path.open(encoding="utf-8"))
            writers = {
                arm: stack.enter_context((views / arm / path.name).open("x", encoding="utf-8", newline="\n"))
                for arm in PROMPTS
            }
            for line in source:
                row = json.loads(line)
                key = row["id"]
                photos_row = [Path(name) for name in row["images"]]
                messages = row["messages"]
                if (key in seen or len(photos_row) != 2 or photos_row[0] == photos_row[1]
                        or not all(p.is_absolute() and p.is_relative_to(project) for p in photos_row)
                        or photos_row[1].stem != key or not row["difficulty"]
                        or [m["role"] for m in messages] != ["user", "assistant"]
                        or messages[0]["content"].count("<image>") != 2
                        or not messages[1]["content"].strip()):
                    raise ValueError("Unexpected supervision, partition, or image identity")
                source_parents = tuple(p.parent for p in photos_row)
                if source_parents not in (
                    (release / "photo", release / "crop"),
                    (legacy_photos / split, legacy_crops / split),
                ):
                    raise ValueError("Source is outside the two published original/crop layouts")
                if photos.setdefault(photos_row[0], split) != split:
                    raise ValueError("An original image path crossed supervised splits")
                seen.add(key)
                rows += 1
                pair.update(json.dumps([key, row["images"], messages[1]["content"]],
                                       ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
                for arm, writer in writers.items():
                    writer.write(json.dumps(example(row, arm), ensure_ascii=False, allow_nan=False) + "\n")
                priority = sha256(key.encode()).digest()
                previous = per_photo.get(photos_row[0])
                if previous is None or priority < previous[0]:
                    per_photo[photos_row[0]] = (priority, row)
        declared = metadata["coverage"][split]
        if rows != declared["rows"] or len(per_photo) != declared["independent_photos"] or len(per_photo) < 4:
            raise ValueError("Observed supervised rows or independent originals changed")
        counts[split] = {"rows": rows, "independent_photos": len(per_photo), "sha256": digest(path),
                         "ordered_source_pair_sha256": pair.hexdigest()}
        chosen[split] = [row for _, row in sorted(per_photo.values(), key=lambda entry: entry[0])[:4]]
    return counts, chosen


def native(project, model, selected):
    import torch
    from swift.model import get_model_processor
    from swift.template import get_template

    if torch.cuda.device_count():
        raise ValueError("The native intake requires a zero-DCU Slurm step")
    with torch.device("meta"):
        dummy, processor = get_model_processor(
            str(model), model_type="qwen3_vl", return_dummy_model=True,
            download_model=False, attn_impl="sdpa", torch_dtype=torch.bfloat16,
        )
    if dummy is None or any(not weight.is_meta for weight in dummy.parameters()):
        raise ValueError("Expected the metadata-only original Qwen model")
    template = get_template(
        processor, template_type="qwen3_vl", max_length=4096, max_pixels=262144,
        padding_side="right", padding_free=False, truncation_strategy="raise",
    )
    template.dummy_model = dummy
    template.set_mode("train")
    result = []
    for split, rows in selected.items():
        for row in rows:
            media = [Path(path).resolve(strict=True) for path in row["images"]]
            if not all(path.is_relative_to(project) and path.is_file() for path in media):
                raise ValueError("Sample media must stay in the authorized project")
            compared = []
            for arm in PROMPTS:
                data = example({**row, "images": [str(path) for path in media]}, arm)
                images = data["images"]
                batch = template.data_collator([template.encode(data)])
                labels, tokens = batch["labels"], batch["input_ids"]
                grid = batch["image_grid_thw"]
                pixels = batch["pixel_values"]
                supervised = int((labels != -100).sum())
                if (list(grid.shape) != [len(images), 3] or not bool((grid > 0).all())
                        or not pixels.numel() or not bool(torch.isfinite(pixels).all())
                        or labels.shape != tokens.shape or not 0 < supervised < tokens.shape[-1] <= 4096):
                    raise ValueError("Native image grids or assistant supervision differ")
                compared.append(labels[labels != -100].tolist())
                result.append({"split": split, "arm": arm, "images": len(images),
                               "tokens": int(tokens.shape[-1]), "supervised_tokens": supervised})
            if compared[0] != compared[1]:
                raise ValueError("The two prompt formats must preserve identical supervised tokens")
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--legacy-photos", required=True, type=Path)
    parser.add_argument("--legacy-crops", required=True, type=Path)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    model = args.model.resolve(strict=True)
    release = args.release.resolve(strict=True)
    legacy_photos = args.legacy_photos.resolve(strict=True)
    legacy_crops = args.legacy_crops.resolve(strict=True)
    if not all(path.is_relative_to(project) for path in
               (model, release, args.output.resolve(), legacy_photos, legacy_crops)):
        raise ValueError("Input and output must stay on shared project storage")
    output = args.output.resolve()
    if output.exists() or not output.parent.is_dir():
        raise ValueError("Choose a new paired training view directory")
    with TemporaryDirectory(dir=output.parent, prefix=".hiertext-v2-") as temporary:
        views = Path(temporary) / "views"
        for arm in PROMPTS:
            (views / arm).mkdir(parents=True, mode=0o700)
        counts, selected = sample(project, release, args.receipt_sha256, views, legacy_photos, legacy_crops)
        result = {
            "receipt_sha256": args.receipt_sha256, "counts": counts, "native": native(project, model, selected),
            "files": {path.relative_to(views).as_posix(): digest(path) for path in sorted(views.glob("*/*.jsonl"))},
            "blind_inputs_opened": False, "blind_gold_opened": False, "publisher_private_assets_opened": False,
            "real_optimizer_updates": 0,
        }
        with (views / "input-receipt.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, allow_nan=False, sort_keys=True)
            stream.write("\n")
        views.rename(output)
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
