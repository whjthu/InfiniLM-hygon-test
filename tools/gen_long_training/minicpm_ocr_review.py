"""Prepare a private, train-only sample for visual OCR preference review."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import unicodedata

import dataset


def compact(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def near_edit(left, right):
    if abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        return sum(a != b for a, b in zip(left, right)) <= 1
    short, long = sorted((left, right), key=len)
    mismatch = next((i for i, (a, b) in enumerate(zip(short, long)) if a != b), len(short))
    return short[mismatch:] == long[mismatch + 1:]


def form(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def ids(row, image):
    identities = {image.stem.casefold()}
    for key in ("image_id", "document_group"):
        if key in row:
            identities.add(str(row[key]).rsplit(":", 1)[-1].strip().casefold())
    identities.discard("")
    return identities


def protected(project, spec):
    names, fingerprints, coverage = set(), set(), {}
    for pin in spec:
        path = dataset.pinned(project, pin["path"], pin["sha256"])
        rows = dataset.read_manifest(path)
        if len(rows) != pin["rows"]:
            raise ValueError("Protected split count differs")
        covered = 0
        for row in rows:
            [image] = [row["image"]] if "image" in row else row["images"]
            path = Path(image).resolve(strict=True)
            if not path.is_relative_to(project):
                raise ValueError("Protected split image leaves the shared project")
            names.update(ids(row, path))
            value = row.get("image_sha256")
            if value is not None:
                if not re.fullmatch("[a-f0-9]{64}", value):
                    raise ValueError("Protected image hash is malformed")
                fingerprints.add(value)
                covered += 1
        coverage[pin["path"]] = dict(rows=len(rows), rows_with_content_sha256=covered, manifest_sha256=pin["sha256"])
    return names, fingerprints, coverage


def filter_reason(candidate, row, names, fingerprints, sharpness):
    [image] = row["images"]
    if ids(row, Path(image)) & names or row["image_sha256"] in fingerprints:
        return "protected_image"
    choices = {compact(v) for v in row["answer_aliases"]} | {compact(candidate["chosen"])}
    rejected = candidate["rejected"]
    value = compact(rejected)
    if value in choices:
        return "normalized_alias"
    phrases = {form(v) for v in row["answer_aliases"]}
    proposal = form(rejected)
    if not value or any(v and f" {v} " in f" {proposal} " for v in phrases):
        return "ambiguous_answer_format"
    if min(map(len, choices)) < 3 or any(near_edit(alias, value) for alias in choices):
        return "borderline_text_difference"
    x0, y0, x1, y1 = row["region_xyxy"]
    quality = row["sharpness_edge_variance"]
    if (not all(math.isfinite(v) for v in (x0, y0, x1, y1, quality))
            or min(x0, y0) < 0 or min(x1 - x0, y1 - y0) <= 0 or quality < sharpness):
        return "weak_region_evidence"
    return None


def prepare(project, spec):
    cfg = json.loads(spec.read_bytes())
    source = dataset.inside(project, cfg["source"])
    review = dataset.inside(project, cfg["review"])
    source_receipt = json.loads(dataset.pinned(source, "receipt.json", cfg["source_receipt_sha256"]).read_bytes())
    review_receipt = json.loads(dataset.pinned(review, "receipt.json", cfg["review_receipt_sha256"]).read_bytes())
    if ("train.jsonl" not in source_receipt["outputs"]
            or review_receipt["preference_training_authorized"] is not False):
        raise ValueError("Source or review receipt does not authorize this frozen review scope")
    original = dataset.read_manifest(dataset.pinned(source, "train.jsonl", cfg["source_train_sha256"]))
    by_id = {row["id"]: row for row in original}
    if len(by_id) != len(original) or not cfg["protected_splits"] or not 1 <= cfg["sample_limit"] <= 1000:
        raise ValueError("Invalid review scope")
    names, fingerprints, coverage = protected(project, cfg["protected_splits"])
    candidates = dataset.read_manifest(dataset.pinned(review, "review-candidates.jsonl", review_receipt["candidates_sha256"]))
    if len(candidates) != review_receipt["outcomes"]["needs_review"]:
        raise ValueError("Frozen candidate subset differs")
    remaining, skipped, seen = [], Counter(), set()
    for c in candidates:
        row = by_id[c["id"]]
        image, = row["images"]
        user, assistant = row["messages"]
        if (c["id"] in seen or row["document_group"] != c["document_group"]
                or Path(image).resolve(strict=True) != Path(c["image"]).resolve(strict=True)
                or user["role"] != "user" or assistant["role"] != "assistant"
                or c["prompt"] != user["content"] or c["chosen"] != assistant["content"]):
            raise ValueError("Candidate differs from pinned OCR source")
        seen.add(c["id"])
        reason = filter_reason(c, row, names, fingerprints, cfg["minimum_sharpness_edge_variance"])
        if reason:
            skipped[reason] += 1
        else:
            remaining.append(dict(c, region_xyxy=row["region_xyxy"], region_polygon=row["region_polygon"],
                                  image_sha256=row["image_sha256"], writing_system=row["writing_system"],
                                  disposition="visual_review_pending"))
    ordered = sorted(remaining, key=lambda row: sha256(f"{cfg['sample_seed']}:{row['id']}".encode()).hexdigest())
    sample = ordered[:cfg["sample_limit"]]
    if not sample:
        raise ValueError("No independent candidates remain")
    for row in sample:
        path = Path(row["image"]).resolve(strict=True)
        if not path.is_relative_to(project) or dataset.file_hash(path) != row["image_sha256"]:
            raise ValueError("Sample image content differs")
    out = dataset.inside(project, cfg["output"])
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    target = out / "visual-review.jsonl"
    dataset.write_rows(target, sample)
    receipt = dict(schema=1, raw_candidates=len(candidates), excluded=dict(skipped), eligible=len(remaining),
                   sampled=len(sample), sample_sha256=dataset.file_hash(target), protected_splits=coverage,
                   protected_identities=len(names), protected_content_hashes=len(fingerprints),
                   claim_sha256=dataset.file_hash(spec), response_validation="pending_visual_review",
                   source_revision_sha256=cfg["source_train_sha256"], preference_training_authorized=False,
                   screening=dict(sample_seed=cfg["sample_seed"], minimum_sharpness_edge_variance=cfg["minimum_sharpness_edge_variance"]),
                   leakage_scope="Image IDs/filenames across all listed splits and exact image SHA where present in those manifests")
    dataset.write(out / "receipt.json", receipt)
    return receipt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("claim", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.project.resolve(strict=True), args.claim), sort_keys=True))


if __name__ == "__main__":
    main()
