"""Build a relation-only MiniCPM Swift dataset from two pinned research inputs."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, unquote, urlsplit

from PIL import Image, ImageOps

import dataset
from open_images_minicpm_ingestion import check_answer, lines


FLICKR_PHOTO = re.compile(r"/photos/([^/]+)/([0-9]+)/?")
ANSWERS = {"left", "right", "above", "below"}


def flickr(url):
    parts = urlsplit(url)
    if parts.hostname not in {"www.flickr.com", "flickr.com"}:
        raise ValueError("Expected a Flickr provenance URL")
    match = FLICKR_PHOTO.fullmatch(unquote(parts.path))
    if match:
        author, photo = match.groups()
        return author.casefold(), photo
    if parts.path == "/photo.gne":
        values = parse_qs(parts.query).get("id", [])
        if len(values) == 1 and re.fullmatch(r"[0-9]+", values[0]):
            return None, values[0]
    raise ValueError("Cannot verify the Flickr photo ID")


def hashes(path, rotations):
    with Image.open(path) as original:
        gray = ImageOps.exif_transpose(original).convert("L")
        thumb = gray.resize((9, 9), Image.Resampling.BILINEAR)
        result = []
        for orientation in range(rotations):
            image = thumb.rotate(90 * orientation)
            values = list(image.getdata())
            result.append(sum((values[row * 9 + col] > values[row * 9 + col + 1]) << (8 * row + col)
                              for row in range(8) for col in range(8)))
        return result


def identity(row, split):
    path, = row["images"]
    roles = [part["role"] for part in row["messages"]]
    if roles != (["user"] if split == "test" else ["user", "assistant"]):
        raise ValueError("Unexpected roles in source row")
    if split != "test" and row["messages"][1]["content"] not in ANSWERS:
        raise ValueError("Non-directional answer in relation-only input")
    return path


def member(root, path):
    path = Path(path)
    return path.relative_to(root) if path.is_absolute() else path


def build(project, claim):
    cfg = claim["data"]
    coco = dataset.inside(project, cfg["original"])
    coco_source = dataset.inside(project, cfg["original_source"])
    oi = dataset.inside(project, cfg["increment"])
    receipt = json.loads(dataset.pinned(coco, "dataset/receipt.json", cfg["original_receipt_sha256"]).read_bytes())
    dataset.pinned(coco_source, "receipt.json", cfg["original_source_receipt_sha256"])
    coco_manifest = lines(dataset.pinned(coco_source, "manifest.jsonl", receipt["manifest_sha256"]))
    release = json.loads(dataset.pinned(oi, "receipt.json", cfg["increment_receipt_sha256"]).read_bytes())
    purpose = json.loads(dataset.pinned(project, cfg["license_purpose_receipt"], cfg["research_use_sha256"]).read_bytes())
    if release["formal_training_authorized"] is not False or purpose["formal_training_authorized"] is not False:
        raise ValueError("Expected the approved bounded-research inputs")
    members = {name: dataset.pinned(oi, name, digest) for name, digest in cfg["increment_files"].items()}
    evidence = {row["id"]: row for row in lines(members["questions-evidence.jsonl"])}
    photos = {row["image_id"]: row for row in lines(members["photo-attribution.jsonl"])}
    coco_rows = {s: lines(dataset.pinned(coco, receipt["outputs"][s], receipt["output_sha256"][s])) for s in dataset.SPLITS}
    coco_photos = {str(dataset.inside(coco_source, row["file"])): row for row in coco_manifest}
    for split, rows in coco_rows.items():
        paths = {identity(row, split) for row in rows}
        if (len(paths) != receipt["groups"][split] or len(rows) != receipt["rows"][split]
                or any(coco_photos[path]["split"] != split for path in paths)):
            raise ValueError("Original COCO relation split changed")

    protected_flickr = [flickr(row["attribution"]["photo_page"]) for row in coco_manifest]
    protected_authors = {author for author, _ in protected_flickr if author is not None}
    protected_ids = {ident for _, ident in protected_flickr}
    protected_sha = {row["sha256"] for row in coco_manifest}
    protected_hash = set()
    for path, row in coco_photos.items():
        protected_hash.update(hashes(dataset.pinned(coco_source, member(coco_source, path), row["sha256"]), 1))

    open_rows = {s: lines(members[f"{s}.jsonl"]) for s in dataset.SPLITS}
    authors, contents, photograph_ids = {}, {}, {}
    chosen, decisions, open_holdout_hashes, paths = [], {}, set(), {}
    holdout_collisions = {"dev": set(), "test": set()}
    for split in ("dev", "test", "train"):
        for row in open_rows[split]:
            item = evidence[row["id"]]
            group = item["group_id"]
            photo = photos[group]
            if (item["split"], photo["split"], item["image_sha256"]) != (split, split, photo["image_sha256"]):
                raise ValueError("Question identity or source split changed")
            path, = row["images"]
            if paths.setdefault(group, path) != path:
                raise ValueError("Photo group has multiple source paths")
            if group not in decisions:
                author, ident = flickr(photo["attribution"]["OriginalLandingURL"])
                if author is None:
                    raise ValueError("Open Images must retain its per-image author account")
                digest = photo["image_sha256"]
                if any(index.setdefault(key, split) != split for index, key in
                       ((authors, author), (authors, photo["author_group_sha256"]),
                        (contents, digest), (photograph_ids, ident))):
                    raise ValueError("Open Images photo, account or content crosses held-out groups")
                path = dataset.pinned(project, member(project, path), digest)
                fingerprints = hashes(path, 4)
                reasons = []
                if author in protected_authors:
                    reasons.append("flickr_account")
                if ident in protected_ids:
                    reasons.append("flickr_photo_id")
                if digest in protected_sha:
                    reasons.append("content_sha256")
                if any((f ^ h).bit_count() <= 4 for f in fingerprints for h in protected_hash):
                    reasons.append("coco_image_dhash_radius_4")
                if split != "train":
                    open_holdout_hashes.add(fingerprints[0])
                    if reasons:
                        holdout_collisions[split].add(group)
                elif any((f ^ h).bit_count() <= 4 for f in fingerprints for h in open_holdout_hashes):
                    reasons.append("open_images_holdout_dhash_radius_4")
                decisions[group] = reasons
            if split == "train" and item["task"] == "relation":
                identity(row, split)
                if not check_answer(item, row["messages"][1]["content"]):
                    raise ValueError("Direction differs from the annotated centers")
                chosen.append((group, row))

    accepted = [(group, row) for group, row in chosen if not decisions[group]]
    before = {group for group, _ in chosen}
    after = {group for group, _ in accepted}
    if (len(chosen), len(before)) != (cfg["incremental_relation_rows_before_cross_source_dedup"],
                                     cfg["incremental_relation_photos_before_cross_source_dedup"]) or not accepted:
        raise ValueError("Expanded relation denominator changed or no legal increment remains")
    coco_rows["train"].extend({key: row[key] for key in ("images", "messages")} for _, row in accepted)
    audit = dict(source_groups=len(before), source_questions=len(chosen), new_groups=len(after),
                 new_questions=len(accepted), exclusions=dict(Counter(reason for group in before for reason in decisions[group])),
                 existing_coco_photos_checked=len(coco_photos), open_images_photos_checked=len(decisions),
                 coco_author_identity_count=sum(author is not None for author, _ in protected_flickr),
                 open_images_holdout_groups_with_coco_collision={s: sorted(groups) for s, groups in holdout_collisions.items()},
                 open_images_development_and_test_used_for_training=False, blind_gold_opened=False,
                 direction_counts=dict(Counter(row["messages"][1]["content"] for _, row in accepted)),
                 cross_source_author_identity="only Flickr account paths; photo.gne ID-only provenance has no author")
    return coco_rows, receipt, audit


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("claim", type=Path)
    parser.add_argument("claim_sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    claim = json.loads(dataset.pinned(project, member(project, args.claim), args.claim_sha256).read_bytes())
    run = dataset.inside(project, member(project, args.output))
    rows, source, audit = build(project, claim)
    dst = run / "dataset"
    dst.mkdir(parents=True)
    outputs = {s: f"dataset/{s}.jsonl" for s in dataset.SPLITS}
    for split, file in outputs.items():
        if split == "train":
            dataset.write_rows(run / file, rows[split])
        else:
            original = dataset.pinned(project / claim["data"]["original"], source["outputs"][split], source["output_sha256"][split])
            with (run / file).open("xb") as stream:
                stream.write(original.read_bytes())
    result = dict(schema=1, model="minicpm", dataset_name="COCO + Open Images: direction only",
                  rows={s: len(rows[s]) for s in dataset.SPLITS}, groups=source["groups"] | {"train": source["groups"]["train"] + audit["new_groups"]},
                  outputs=outputs, output_sha256={s: dataset.file_hash(run / file) for s, file in outputs.items()},
                  claim_sha256=args.claim_sha256, audit=audit, formal_training_authorized=False)
    dataset.write(dst / "receipt.json", result)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
