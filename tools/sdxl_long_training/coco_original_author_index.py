"""Join a frozen COCO release to the original Flickr/YFCC author index."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

from data import digest, rows, write

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from open_images_yfcc_index import scan


COCO = "datasets/multimodal-releases/gen02-coco2017-captions-6000-256-fixed-holdouts-v2"
COCO_PINS = {
    "manifest.jsonl": "4ec3fc6f086ab29c186efaa6989f2e6244e2ff4a0f5e0ce2b6d1f699702da45d",
    "receipt.json": "c196a7535a3beaf3aab26c1c43df7550aaf62cdd68fbd4d6e3d9622be2b9bb69",
    "dev.jsonl": "6719dbffb746bbe5bd720b9d6ea8927b1a86492ae5e7286aaa523ac14a3fc9a3",
    "test.jsonl": "43b4b465bf28c3bdfe9529d2a86108d91645d052adf197ee67f3f89e1f15a009",
}
ARCHIVE = "datasets/domain-public-v1/yfcc100m-flickr-license-archive"
ARCHIVE_RECEIPT = "783b2f92b93fbaeba88df8d6a5eacbf741ccd1bf549ee4cf5fce34511bb1fd9c"
ARCHIVE_SHA = "6289a0cc681b3ac458bde97b66387ce4ece90fba13e82b24e7c77e64dd1e0cab"
ARCHIVE_BYTES = 16_126_080_994
COUNTS = {"train": 6000, "dev": 256, "test": 256}
NSID = re.compile(r"[0-9]+@n[0-9]{2}")
PAGE = re.compile(r"/photos/([^/]+)/([0-9]+)/?")
STATIC = re.compile(r"([0-9]+)_([0-9a-fA-F]{6,64})(?:_[a-z])?\.jpg")
HEX = re.compile(r"[a-f0-9]{64}")
LICENSE = "https://creativecommons.org/licenses/by/2.0/"


def photo_identity(source, *, canonical=False):
    url = urlsplit(source)
    if url.scheme not in ("http", "https") or url.username or url.password or url.port or url.fragment:
        raise ValueError("Unexpected Flickr URL")
    host = url.hostname or ""
    if host in {"www.flickr.com", "flickr.com"}:
        if (page := PAGE.fullmatch(url.path)) and not url.query:
            username = page[1].lower()
            author = username if NSID.fullmatch(username) else None
            return page[2], None, author
        if canonical and url.path == "/photo.gne":
            values = parse_qs(url.query, strict_parsing=True)
            if set(values) == {"id"} and len(values["id"]) == 1 and re.fullmatch(r"[0-9]+", values["id"][0]):
                return values["id"][0], None, None
    if not canonical and host.endswith(".staticflickr.com") and not url.query:
        if image := STATIC.fullmatch(url.path.rsplit("/", 1)[-1]):
            return image[1], image[2].lower(), None
    raise ValueError("Unsupported Flickr source identity")


def roster(source, expected):
    candidates, identities = {}, {}
    used_coco, used_bytes = set(), set()
    counts = Counter()
    for row in source:
        ident, split, image_sha = row["id"], row["split"], row["sha256"]
        official_id = row["official_image_id"]
        if (split not in expected or type(official_id) is not int or ident != f"coco-{official_id}"
                or official_id in used_coco or image_sha in used_bytes or not HEX.fullmatch(image_sha)
                or row["license"] != "CC-BY-2.0" or row["license_url"] != LICENSE):
            raise ValueError("Unexpected or duplicate COCO row")
        counts[split] += 1
        used_coco.add(official_id)
        used_bytes.add(image_sha)
        item = dict(id=ident, split=split, image_sha256=image_sha, source=row["source"])
        candidates[ident] = item
        try:
            photo, secret, author = photo_identity(row["source"])
            declared = row["attribution"]["photo_page"]
            if photo_identity(declared, canonical=True)[0] != photo:
                raise ValueError("COCO attribution page points to another photo")
        except (ValueError, KeyError, TypeError):
            item["unresolved"] = "invalid_frozen_flickr_identity"
            continue
        item.update(flickr_photo_id=photo, secret=secret, expected_author=author)
        identities.setdefault(photo, []).append(ident)
    if counts != expected:
        raise ValueError(f"Expected the complete COCO roster: {dict(counts)}")
    return candidates, identities


def attribute(candidates, identities, records, conflicts):
    verified, unresolved = [], []
    for ident, row in candidates.items():
        photo = row.get("flickr_photo_id")
        result = {key: value for key, value in row.items()
                  if key not in {"secret", "expected_author", "unresolved"}}
        why = row.get("unresolved")
        if not why:
            if len(identities[photo]) != 1:
                why = "duplicate_flickr_identity"
            elif photo in conflicts:
                why = "index_conflict"
            elif photo not in records:
                why = "not_in_index"
            else:
                author, allowed, secrets, evidence = records[photo]
                if not NSID.fullmatch(author) or not HEX.fullmatch(evidence):
                    why = "invalid_index_author_or_evidence"
                elif not allowed:
                    why = "index_not_cc_by_2_0"
                elif row["secret"] is not None and row["secret"] not in secrets:
                    why = "source_secret_mismatch"
                elif row["expected_author"] is not None and row["expected_author"] != author:
                    why = "original_author_conflict"
        if why:
            unresolved.append(dict(result, reason=why))
        else:
            verified.append(dict(result, creator_flickr_id=author, license_url=LICENSE,
                                 photo_page=f"https://www.flickr.com/photos/{author.upper()}/{photo}/",
                                 index_row_sha256=evidence, source_secret_matched=row["secret"] is not None))
    return verified, unresolved


def shared(path):
    fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", str(path)],
                                 text=True, timeout=8).strip()
    if fs not in {"afs", "openafs", "nfs", "nfs4"}:
        raise ValueError("Use the project shared filesystem")


def emit(path, entries):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for entry in entries:
            f.write(json.dumps(entry, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")


def require_complete_author_sidecar(sidecar, sidecar_sha, source):
    receipt = sidecar / "receipt.json"
    if digest(receipt) != sidecar_sha:
        raise ValueError("Frozen COCO author receipt changed")
    report = json.loads(receipt.read_bytes())
    if (report["source_pins"] != COCO_PINS or report["expected"] != COUNTS or report["verified"] != COUNTS
            or report["index_acquisition_receipt_sha256"] != ARCHIVE_RECEIPT
            or report["index_acquisition_archive_sha256"] != ARCHIVE_SHA
            or report["complete_author_coverage"] is not True or report["unresolved"]):
        raise ValueError("Complete original COCO author attribution is still pending")
    for name in ("attributions.jsonl", "unresolved.jsonl"):
        if digest(sidecar / name) != report["outputs"][name]:
            raise ValueError(f"Frozen author coverage differs: {name}")
    if (sidecar / "unresolved.jsonl").stat().st_size:
        raise ValueError("Author sidecar still contains unresolved photos")
    candidates, identities = roster(source, COUNTS)
    restored = {}
    for row in rows(sidecar / "attributions.jsonl"):
        ident = row["id"]
        upstream = candidates[ident]
        photo, _, page_author = photo_identity(row["photo_page"], canonical=True)
        author = row["creator_flickr_id"]
        if (ident in restored or upstream.get("unresolved") or len(identities[photo]) != 1
                or row["split"] != upstream["split"] or row["source"] != upstream["source"]
                or row["image_sha256"] != upstream["image_sha256"] or photo != upstream["flickr_photo_id"]
                or row["flickr_photo_id"] != photo or page_author != author or row["license_url"] != LICENSE
                or not HEX.fullmatch(row["index_row_sha256"])
                or (upstream["secret"] is not None) != row["source_secret_matched"]
                or upstream["expected_author"] not in (None, author)):
            raise ValueError(f"Author evidence does not match original COCO photo: {ident}")
        restored[ident] = row
    if restored.keys() != candidates.keys():
        raise ValueError("Author sidecar does not enumerate all frozen COCO photos")


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("project", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    root = args.project.resolve(strict=True)
    output = args.output.resolve()
    if not output.is_relative_to(root) or output.exists() or args.output.is_symlink():
        raise ValueError("Use a new directory inside the project")
    shared(output.parent)
    coco = root / COCO
    index = root / ARCHIVE
    shared(coco)
    shared(index)
    for name, pin in COCO_PINS.items():
        if digest(coco / name) != pin:
            raise ValueError(f"Pinned COCO input differs: {name}")
    receipt = index / "receipt.json"
    if digest(receipt) != ARCHIVE_RECEIPT:
        raise ValueError("YFCC acquisition receipt differs")
    info = json.loads(receipt.read_bytes())
    archive = (index / info["path"]).resolve(strict=True)
    if (not archive.is_relative_to(index) or info["state"] != "complete" or info["sha256"] != ARCHIVE_SHA
            or archive.stat().st_size != ARCHIVE_BYTES):
        raise ValueError("Expected the originally verified YFCC archive")
    candidates, identities = roster(rows(coco / "manifest.jsonl"), COUNTS)
    stat = archive.stat()

    def progress(*status):
        print(json.dumps(status, ensure_ascii=False), file=sys.stderr, flush=True)

    records, conflicts, scan_evidence = scan(archive, identities, progress)
    after = archive.stat()
    if (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError("YFCC source changed during scan")
    verified, unresolved = attribute(candidates, identities, records, conflicts)
    with TemporaryDirectory(prefix=".coco-authors-", dir=output.parent) as temp:
        stage = Path(temp) / "release"
        stage.mkdir()
        emit(stage / "attributions.jsonl", verified)
        emit(stage / "unresolved.jsonl", unresolved)
        report = {
            "schema": 1, "source_pins": COCO_PINS, "index_acquisition_receipt_sha256": ARCHIVE_RECEIPT,
            "index_acquisition_archive_sha256": ARCHIVE_SHA, "expected": COUNTS, "scan": scan_evidence,
            "verified": {split: sum(row["split"] == split for row in verified) for split in COUNTS},
            "unresolved": dict(Counter(row["reason"] for row in unresolved)),
            "complete_author_coverage": not unresolved,
            "outputs": {name: digest(stage / name) for name in ("attributions.jsonl", "unresolved.jsonl")},
        }
        write(stage / "receipt.json", report)
        stage.rename(output)
    print(json.dumps(dict(report, receipt_sha256=digest(output / "receipt.json")), sort_keys=True))


if __name__ == "__main__":
    main()
