"""Verify a corrected HierText release and exercise the native two-image Qwen template on CPU."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from audio_release_preflight import compare, pinned, read_release, rows, under


def read(path, pin):
    return json.loads(pinned(path, pin).read_bytes())


def source_receipts(project, spec):
    root = under(project, spec["release"])
    receipt = read(root / "receipt.json", spec["receipt_sha256"])
    correction = read(under(project, spec["correction"]), spec["correction_sha256"])
    readiness = read(under(project, spec["source_readiness"]), spec["source_readiness_sha256"])
    if (correction["receipt_sha256"] != spec["receipt_sha256"] or Path(correction["receipt"]).resolve() != root / "receipt.json"
            or receipt["version_id"] != correction["version_id"] or correction["annotation_license"] != "CC-BY-SA-4.0"
            or correction["supersedes_license_field"] != receipt["license"]
            or readiness["license_correction_sha256"] != spec["correction_sha256"]
            or readiness["receipt_sha256"] != spec["receipt_sha256"]
            or readiness["train_sha256"] != spec["train_sha256"]
            or receipt["formal_training_authorized"] or readiness["formal_training_authorized"]):
        raise ValueError("The source release/correction/readiness chain or allowed scope changed")
    return root, receipt, correction


def historical_ids(project, spec, receipt):
    old_root = under(project, spec["protected_textvqa"])
    expected = receipt["protected_media"]
    old = read(old_root / "data.json", expected["textvqa_receipt_sha256"])
    images, identifiers = set(), set()
    for split in ("train", "dev"):
        records = rows(pinned(old_root / f"{split}.jsonl", old["jsonl_sha256"][split]))
        files = {row["images"][0] for row in records}
        if len(files) != old["images"][split]:
            raise ValueError("Historical TextVQA photo denominator changed")
        images.update(files)
    identifiers.update(Path(path).stem.casefold() for path in images)
    for annotation in expected["textocr"].values():
        data = read(under(project, annotation["path"]), annotation["sha256"])
        identifiers.update(str(ident).casefold() for ident in data["imgs"])
    if len(identifiers) != expected["protected_photo_ids"] or len(images) != expected["protected_media_hashed"]:
        raise ValueError("Historical ID or exact image denominator differs from source evidence")
    return identifiers, len(images)


def cohort(project, root, receipt, protected, train_sha):
    files = receipt["outputs"]
    if files["train.jsonl"]["sha256"] != train_sha:
        raise ValueError("Expected the exact supervised manifest")
    facts = {}
    for asset in rows(pinned(root / "assets.private.jsonl", files["assets.private.jsonl"]["sha256"])):
        ident = asset["id"]
        if ident in facts:
            raise ValueError("Repeated private asset identity")
        facts[ident] = {k: asset[k] for k in ("image_id", "image_sha256", "crop_sha256", "image_rights", "split", "group")}
    seen, photo_groups, raw_groups, photographer_groups = set(), {}, {}, {}
    sampled, summary = {}, {}
    for split in ("train", "dev", "test"):
        roster = []
        photos, photographers = set(), set()
        path = pinned(root / f"{split}.jsonl", files[f"{split}.jsonl"]["sha256"])
        for row in rows(path):
            ident = row["id"]
            asset = facts[ident]
            roles = ["user"] if split == "test" else ["user", "assistant"]
            media = row["images"]
            messages = row["messages"]
            rights = asset["image_rights"]
            if (ident in seen or asset["split"] != split or not asset["group"] or len(media) != 2
                    or [m["role"] for m in messages] != roles or messages[0]["content"].count("<image>") != 2
                    or any(not m["content"].strip() for m in messages)
                    or asset["image_id"].casefold() in protected
                    or not rights["Author"] or not rights["OriginalLandingURL"]
                    or rights["License"].rstrip("/") != "https://creativecommons.org/licenses/by/2.0"):
                raise ValueError("Image pair, attribution, split or original identity mismatch")
            orig, crop = (under(project, path) for path in media)
            if orig == crop or not crop.is_relative_to(root / split) or crop.stem != ident:
                raise ValueError("Expected a source photo followed by its bound split crop")
            photographic_id = asset["image_id"]
            for binding, name in ((photo_groups, photographic_id), (raw_groups, asset["image_sha256"]),
                                  (photographer_groups, asset["group"])):
                if binding.setdefault(name, split) != split:
                    raise ValueError("Photo, source bytes or photographer crossed splits")
            seen.add(ident)
            photos.add(photographic_id)
            photographers.add(asset["group"])
            roster.append((row, asset, orig, crop))
        observed = {"rows": len(roster), "independent_photos": len(photos), "photographers": len(photographers)}
        if observed != receipt["coverage"][split]:
            raise ValueError("Exact declared HierText cohort size changed")
        summary[split] = observed
        selected = set()
        sampled[split] = []
        for row, asset, photo, crop in sorted(roster, key=lambda value: sha256(value[0]["id"].encode()).digest()):
            if asset["image_id"] not in selected:
                pinned(photo, asset["image_sha256"])
                pinned(crop, asset["crop_sha256"])
                selected.add(asset["image_id"])
                sampled[split].append({"messages": row["messages"], "images": [str(photo), str(crop)]})
            if len(selected) == 2:
                break
        if len(selected) != 2:
            raise ValueError("Expected two distinct photos per split in the native intake")
    if seen != facts.keys():
        raise ValueError("Unreferenced or missing private asset metadata")
    return summary, sampled


def encode(project, spec, sampled):
    import torch
    from swift.model import get_model_processor
    from swift.template import get_template

    if torch.cuda.device_count():
        raise ValueError("This HierText intake uses zero visible accelerator cards")
    with torch.device("meta"):
        model, processor = get_model_processor(
            str(under(project, spec["model"])), model_type="qwen3_vl", return_dummy_model=True,
            download_model=False, attn_impl="sdpa", torch_dtype=torch.bfloat16,
        )
    if model is None or any(not parameter.is_meta for parameter in model.parameters()):
        raise ValueError("Native intake requires a metadata-only Qwen model")
    template = get_template(processor, template_type="qwen3_vl", max_length=4096, max_pixels=262144,
                            padding_side="right", padding_free=False, truncation_strategy="raise")
    template.dummy_model = model
    out = []
    for split, data in sampled.items():
        template.set_mode("pt" if split == "test" else "train")
        for row in data:
            batch = template.data_collator([template.encode(row)])
            grid = batch["image_grid_thw"]
            pixels = batch["pixel_values"]
            tokens, labels = batch["input_ids"], batch.get("labels")
            if (list(grid.shape) != [2, 3] or not bool((grid > 0).all()) or not pixels.numel()
                    or not bool(torch.isfinite(pixels).all()) or not 0 < tokens.shape[-1] <= 4096):
                raise ValueError("Unexpected native two-image grid, pixels or sequence length")
            valid = None if labels is None else int((labels != -100).sum())
            if split == "test":
                if valid not in (None, 0):
                    raise ValueError("Blind input contains supervised tokens")
            elif not valid or labels.shape != tokens.shape:
                raise ValueError("Supervised row lost its assistant targets")
            out.append({"split": split, "tokens": int(tokens.shape[-1]), "native_images": int(grid.shape[0]),
                        "supervised_tokens": valid, "native_pixel_values": int(pixels.numel())})
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("project", "plan"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    spec = read(under(project, args.plan), args.plan_sha256)
    root, receipt, correction = source_receipts(project, spec)
    protected, protected_images = historical_ids(project, spec, receipt)
    counts, sampled = cohort(project, root, receipt, protected, spec["train_sha256"])
    native = encode(project, spec, sampled)
    audio = [read_release(project, under(project, x["path"]), x["sha256"], "asr", samples=2) for x in spec["audio"]]
    relationship = compare(*audio)
    if (not relationship["same_holdout"] or relationship["train_intersection"]["ids"] != 20000
            or relationship["cross_release_train_to_holdout_group_overlap"]
            or relationship["cross_release_train_to_holdout_pcm_overlap"]):
        raise ValueError("80k audio differs from the agreed nested-data holdout relationship")
    print(json.dumps({"qwen_counts": counts, "qwen_native": native, "annotation_license": correction["annotation_license"],
                      "photo_license": correction["photo_license"], "historical_ids_checked": len(protected),
                      "historical_textvqa_content_audit_images": protected_images,
                      "historical_textvqa_content_audit": "inherited from the pinned source; historical IDs independently checked",
                      "weights_loaded": False, "optimizer_updates": 0, "train_authorized": False,
                      "audio_comparison": relationship,
                      "audio_counts": [item[0]["counts"] for item in audio]}, allow_nan=False, ensure_ascii=False))


if __name__ == "__main__":
    main()
