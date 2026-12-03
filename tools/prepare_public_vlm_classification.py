"""Validate a frozen public classification release and materialize a research training view."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import tempfile

from prepare_vlm_two_task_mix import digest, jsonl, pinned


def write(path, doc):
    path.write_text(json.dumps(doc, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def load_release(project, case):
    release = (project / case["release"]).resolve(strict=True)
    if not release.is_relative_to(project):
        raise ValueError("Release must remain on the project filesystem")
    receipt = json.loads(pinned(release, "receipt.json", case["release_sha256"]).read_bytes())
    if receipt["version_id"] != release.name:
        raise ValueError("Publisher release identity differs")
    return release, receipt


def prepare(project, case, output):
    release, receipt = load_release(project, case)
    if output.exists() or not output.is_relative_to(project):
        raise ValueError("Expected a fresh research output on the shared project")
    kinds, source_pins, paths, ids, digests = {}, {}, {}, set(), {}
    classes = {}
    for split, spec in case["splits"].items():
        index = spec["publisher_key"]
        descriptor = receipt["outputs"][index]
        original = pinned(release, spec["file"], descriptor["sha256"])
        expected = spec["rows"]
        counts = Counter()
        exported = []
        for row in jsonl(original):
            ident = row["id"]
            if not ident or ident in ids:
                raise ValueError("Duplicate or empty release example identity")
            ids.add(ident)
            image, = row["images"]
            media = pinned(project, image)
            if media.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                raise ValueError("Unsupported visual input")
            if media not in paths:
                paths[media] = digest(media)
            pin = paths[media]
            if digests.setdefault(pin, split) != split:
                raise ValueError("Identical image bytes cross the declared split")
            messages = row["messages"]
            phases = ["user"] if split == "test" else ["user", "assistant"]
            if ([message["role"] for message in messages] != phases
                    or not messages[0]["content"].startswith("<image>")
                    or any(not message["content"].strip() for message in messages)):
                raise ValueError("Unexpected supervised or blind prompt format")
            if split != "test":
                counts[messages[-1]["content"].strip()] += 1
            record = dict(images=[str(media)], messages=messages)
            if split == "test":
                record["id"] = ident
            exported.append((record, pin))
        if len(exported) != expected:
            raise ValueError(f"{split} example count differs from the approved intake")
        kinds[split], classes[split], source_pins[split] = exported, dict(counts), descriptor["sha256"]
    if set(kinds) != {"train", "dev", "test"} or not classes["train"] or not classes["dev"]:
        raise ValueError("Training and development labels are required")
    if set(classes["dev"]) - set(classes["train"]):
        raise ValueError("Development contains a class missing from training")
    # Blind answer contents are not read or copied by this training preparation.
    holdout_gold = receipt["outputs"][case["gold_key"]]["sha256"]
    with tempfile.TemporaryDirectory(prefix=".vlm-classification-", dir=output.parent) as tmp:
        staging = Path(tmp) / "packed"
        native = staging / ("data" if case["model"] == "gemma" else "dataset")
        native.mkdir(parents=True)
        hashes, media = {}, {}
        for split, records in kinds.items():
            name = native / f"{split}.jsonl"
            with name.open("x", encoding="utf-8", newline="\n") as stream:
                for row, pin in records:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                    if split != "test":
                        media[row["images"][0]] = dict(sha256=pin, split=split)
            hashes[split] = digest(name)
        facts = dict(schema=1, source=case["title"], version=release.name, rows={k: len(v) for k, v in kinds.items()},
                     unique_images=len(digests), class_counts=classes, source_release_sha256=case["release_sha256"],
                     original_manifest_sha256=source_pins, blind_gold_sha256=holdout_gold,
                     scope="isolated_research", formal_training_authorized=False)
        if case["model"] == "gemma":
            write(native / "media.json", media)
            proof = native / "data.json"
            write(proof, dict(facts, model_key="gemma", jsonl_sha256=hashes, media_sha256=digest(native / "media.json")))
        elif case["model"] == "minicpm":
            proof = native / "receipt.json"
            write(proof, dict(facts, model="minicpm", dataset_name=case["title"], output_sha256=hashes,
                              manifest_sha256=case["release_sha256"],
                              groups={k: spec["groups"] for k, spec in case["splits"].items()},
                              outputs={k: f"dataset/{k}.jsonl" for k in kinds}))
        else:
            raise ValueError("Unsupported native training consumer")
        result_sha = digest(proof)
        staging.rename(output)
    return dict(facts, native_receipt_sha256=result_sha)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "plan"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--case", required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    config = json.loads(pinned(project, args.plan, args.plan_sha256).read_bytes())
    if config["schema"] != 1:
        parser.error("Unsupported candidate schema")
    case = config["jobs"][args.case]
    output = (project / case["output"]).resolve()
    result = prepare(project, case, output)
    # Keep detailed class labels and all input paths on shared storage.
    result.pop("class_counts")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
