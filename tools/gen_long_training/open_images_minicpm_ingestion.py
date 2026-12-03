"""Read the frozen Open Images research inputs through MiniCPM's native Swift template."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def pinned(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Frozen source differs: {path.name}")
    return path


def lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, sort_keys=True)
        stream.write("\n")


def box(value):
    x, y, w, h = value
    if not all(math.isfinite(v) for v in value) or min(x, y) < 0 or min(w, h) <= 0:
        raise ValueError("Invalid geometry evidence")
    return x + w / 2, y + h / 2, w * h


def check_answer(record, answer):
    data = record["evidence"]
    if record["task"] == "size":
        areas = {label: box(value)[2] for label, value in data["box_xywh"].items()}
        if len(areas) != 2 or answer not in areas:
            raise ValueError("Unexpected size geometry")
        large, small = sorted(areas.values(), reverse=True)
        return large > small and areas[answer] == large
    if record["task"] != "relation":
        raise ValueError("Unknown geometry task")
    x, y, _ = box(data["subject_bbox_xywh"])
    xx, yy, _ = box(data["object_bbox_xywh"])
    checked = {"left": x < xx, "right": x > xx, "above": y < yy, "below": y > yy}
    return checked[answer]


def evaluate_release(project, root, cfg):
    metadata = json.loads(pinned(root / "receipt.json", cfg["receipt_sha256"]).read_bytes())
    if metadata["formal_training_authorized"] is not False:
        raise ValueError("Data differs from the registered research version")
    sources = {name: pinned(root / name, digest) for name, digest in cfg["release_files"].items()}
    evidence = lines(sources["questions-evidence.jsonl"])
    gold = lines(sources["gold.private.jsonl"])
    items = {r["id"]: r for r in evidence}
    test_labels = {r["id"]: r for r in gold}
    photos = {r["image_id"]: r for r in lines(sources["photo-attribution.jsonl"])}
    if (len(items) != len(evidence) or len(test_labels) != len(gold)
            or len(gold) != cfg["blind_questions"] or len(photos) != cfg["photos"]):
        raise ValueError("Frozen release denominators differ")
    owners, hashes, ids, seen = {}, {}, {}, set()
    for photo in photos.values():
        split = photo["split"]
        for index, key in [(owners, "author_group_sha256"), (hashes, "image_sha256"), (ids, "source_photo_id")]:
            if index.setdefault(photo[key], split) != split:
                raise ValueError("Photo, author or content crosses splits")
    splits, mismatches = {}, Counter()
    inputs = {}
    for split in ("train", "dev", "test"):
        rows = lines(sources[split + ".jsonl"])
        if len(rows) != metadata["counts"][split]["rows"]:
            raise ValueError("Frozen split count differs")
        inputs[split] = rows
        tasks = Counter()
        for r in rows:
            key = r["id"]
            record = items[key]
            group = photos[record["group_id"]]
            image, = r["images"]
            media = Path(image).resolve(strict=True)
            roles = [m["role"] for m in r["messages"]]
            if (key in seen or record["split"] != split or group["split"] != split
                    or not media.is_relative_to(project) or group["image_sha256"] != record["image_sha256"]
                    or roles != (["user"] if split == "test" else ["user", "assistant"])
                    or not r["messages"][0]["content"].startswith("<image>\n")):
                raise ValueError("Question or photo crosses split or its inputs are malformed")
            seen.add(key)
            tasks[record["task"]] += 1
            if split == "test" and test_labels[key]["task"] != record["task"]:
                raise ValueError("A blind label declares a different task")
            answer = test_labels[key]["answer"] if split == "test" else r["messages"][1]["content"]
            if not check_answer(record, answer):
                mismatches[(split, record["task"])] += 1
        splits[split] = dict(rows=len(rows), tasks=dict(tasks))
    if {r["id"] for r in inputs["test"]} != set(test_labels) or set(items) != seen:
        raise ValueError("Some prompts, evidence or labels are unmatched")
    audit = dict(splits=splits, photos=len(photos), authors=len(owners), evidence=len(items),
                 mismatches={f"{split}/{task}": count for (split, task), count in mismatches.items()},
                 proof=dict(relation="sign of the relevant center displacement", size="strictly larger bounding-box area"),
                 blind_gold_used_by_training_reader=False, formal_training_authorized=False)
    return audit, inputs


def ingest(project, cfg, labels, items, output):
    import torch
    from swift.model import get_model_processor
    from swift.template import get_template

    model_path = project / cfg["model"]
    model, processor = get_model_processor(str(model_path), model_type="minicpmv4_6", load_model=False,
                                           download_model=False, device_map="cpu", attn_impl="sdpa",
                                           torch_dtype=torch.bfloat16)
    if model is not None:
        raise ValueError("Preflight unexpectedly loaded base weights")
    template = get_template(processor, template_type="minicpmv4_6", max_length=4096, max_pixels=262144,
                            padding_side="right", padding_free=False, truncation_strategy="raise")
    template.set_mode("train")
    encoded = []
    for split, n in (("train", cfg["train_samples"]), ("dev", cfg["dev_samples"])):
        for index, r in enumerate(labels[split][:n]):
            img = Path(r["images"][0]).resolve(strict=True)
            pinned(img, items[r["id"]]["image_sha256"])
            text = {"images": [str(img)], "messages": r["messages"]}
            item = template.encode(text)
            batch = template.data_collator([item])
            tokens, gold = batch["input_ids"], batch["labels"]
            pixels = batch["pixel_values"]

            def tensor_count(value):
                if isinstance(value, torch.Tensor):
                    return value.numel() if torch.isfinite(value).all() else 0
                if isinstance(value, (list, tuple)):
                    return sum(map(tensor_count, value))
                return 0

            valid = int((gold != -100).sum())
            count = tensor_count(pixels)
            if tokens.shape != gold.shape or not 0 < tokens.shape[-1] <= 4096 or valid == 0 or count == 0:
                raise ValueError("Native image tensor, token window or assistant supervision differs")
            encoded.append(dict(split=split, ordinal=index, tokens=tokens.shape[-1], supervised_tokens=valid, pixels=count))
    write(output / "ingestion-result.json", dict(encoded=encoded, model_type="minicpmv4_6", base_weights_loaded=False,
                                                optimizer_updates=0, gold_in_template=False, step=step(cfg)))


def step(cfg):
    handle = os.environ.get("SLURM_STEP_ID", "")
    if os.environ.get("SLURM_JOB_ID") != cfg["parent"] or not handle.isdecimal():
        raise ValueError("Expected the claimed Slurm parent")
    return cfg["parent"] + "." + handle


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("qa", "ingest"))
    for name in ("project", "claim"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    cfg = json.loads(args.claim.read_bytes())
    project = args.project.resolve(strict=True)
    root, out = (project / cfg[k] for k in ("release", "output"))
    if args.action == "qa":
        audit, _ = evaluate_release(project, root, cfg)
        write(out / "qa-result.json", dict(audit, step=step(cfg)))
        if audit["mismatches"]:
            raise ValueError("Independent geometry QA found disagreements")
        return
    audit = json.loads((out / "qa-result.json").read_bytes())
    if audit["step"] != step(cfg) or audit["mismatches"]:
        raise ValueError("No passing independent QA receipt for this step")
    inputs = {name: lines(pinned(root / (name + ".jsonl"), cfg["release_files"][name + ".jsonl"]))
              for name in ("train", "dev")}
    path = pinned(root / "questions-evidence.jsonl", cfg["release_files"]["questions-evidence.jsonl"])
    evidence = {r["id"]: r for r in lines(path) if r["split"] in {"train", "dev"}}
    ingest(project, cfg, inputs, evidence, out)


if __name__ == "__main__":
    main()
