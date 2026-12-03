"""Create a new training cohort from an immutable row-level rights review."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import dataset


def build(project, claim):
    source = dataset.inside(project, claim["source"])
    receipt = dataset.pinned(source, "dataset/receipt.json", claim["source_receipt_sha256"])
    doc = json.loads(receipt.read_bytes())
    rights = dataset.pinned(project, claim["rights_review"], claim["rights_review_sha256"])
    review = json.loads(rights.read_bytes())
    ledger = dataset.pinned(rights.parent, "row-rights.private.jsonl", review["row_ledger_sha256"])
    if review["decision"] != "held_not_authorized_for_requested_dose" or doc["output_sha256"]["train"] != claim["train_sha256"]:
        raise ValueError("The original cohort and its rights review must match the filter claim")
    train = dataset.pinned(source, doc["outputs"]["train"], claim["train_sha256"])
    allowed = set(claim["allow_classes"])
    accepted, images, counts, retained = [], set(), Counter(), Counter()
    with train.open("rb") as samples, ledger.open("rb") as proofs:
        for index, (line, proof) in enumerate(zip(samples, proofs, strict=True), 1):
            row, evidence = json.loads(line), json.loads(proof)
            value = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            if evidence["row_index"] != index or evidence["train_row_sha256"] != sha256(value).hexdigest():
                raise ValueError(f"Rights evidence does not identify the immutable training sample at row {index}")
            label = evidence["class"]
            counts[label] += 1
            if label in allowed:
                [image] = row["images"]
                accepted.append(line)
                images.add(image)
                retained[label] += 1
    if dict(counts) != claim["expected_classes"] or dict(retained) != {name: counts[name] for name in allowed}:
        raise ValueError("Rights categories do not match the reviewed denominator")
    if len(images) != claim["expected_train_groups"] or len(accepted) != claim["expected_train_rows"]:
        raise ValueError("The reviewed train subset has an unexpected image or question denominator")

    run = dataset.inside(project, claim["output"])
    split_dir = run / "dataset"
    original_eval = {name: dataset.pinned(source, doc["outputs"][name], doc["output_sha256"][name])
                     for name in ("dev", "test")}
    split_dir.mkdir(mode=0o700, parents=True)
    files = {name: f"dataset/{name}.jsonl" for name in dataset.SPLITS}
    for name, target in files.items():
        with (run / target).open("xb") as out:
            if name == "train":
                out.writelines(accepted)
            else:
                out.write(original_eval[name].read_bytes())
    manifest = dict(schema=1, source_receipt_sha256=claim["source_receipt_sha256"],
                    rights_review_sha256=claim["rights_review_sha256"], row_ledger_sha256=dataset.file_hash(ledger),
                    classes_observed=dict(counts), classes_retained=dict(retained),
                    files_sha256={name: dataset.file_hash(run / path) for name, path in files.items()})
    dataset.write(split_dir / "manifest.json", manifest)
    result = dict(schema=1, model=doc["model"], dataset_name=claim["title"],
                  rows=doc["rows"] | {"train": len(accepted)}, groups=doc["groups"] | {"train": len(images)},
                  outputs=files, output_sha256=manifest["files_sha256"], manifest_sha256=dataset.file_hash(split_dir / "manifest.json"),
                  rights_review_sha256=claim["rights_review_sha256"], source_receipt_sha256=claim["source_receipt_sha256"],
                  excluded_train_rows=doc["rows"]["train"] - len(accepted),
                  formal_training_authorized=False, permitted_scope="cohort construction pending review of the new exact training release")
    dataset.write(split_dir / "receipt.json", result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("claim")
    parser.add_argument("claim_sha256")
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    claim = json.loads(dataset.pinned(project, args.claim, args.claim_sha256).read_bytes())
    print(json.dumps(build(project, claim), allow_nan=False))


if __name__ == "__main__":
    main()
