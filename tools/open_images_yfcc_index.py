"""Stream the pinned YFCC index and quarantine inconsistent candidate records."""

from collections import Counter
import gzip
from hashlib import sha256
from pathlib import Path
import re
import tarfile
from urllib.parse import urlparse


COMPLETE_ROWS = 100_000_000
MEMBER_BYTES = 47_713_924_657
PHOTO_PAGE = re.compile(r"/photos/[^/]+/([0-9]+)/?")


def license_record(fields, photo, raw):
    if len(fields) != 23:
        return None, "field_count"
    try:
        owner = fields[1].decode("ascii").lower()
        url = urlparse(fields[13].decode())
        license = urlparse(fields[16].decode())
        secrets = {fields[i].decode("ascii").lower() for i in (19, 20)}
    except (UnicodeError, ValueError):
        return None, "malformed_encoding_or_url"
    match = PHOTO_PAGE.fullmatch(url.path)
    if not match or match[1] != photo or url.hostname not in {"www.flickr.com", "flickr.com"}:
        return None, "photo_page_identity"
    if not owner:
        return None, "missing_author"
    allowed = license.hostname == "creativecommons.org" and license.path.rstrip("/") == "/licenses/by/2.0"
    return (owner, allowed, secrets, sha256(raw).hexdigest()), None


def scan(path, candidates, progress):
    keys = {key.encode("ascii"): key for key in candidates}
    records, conflicts, reasons = {}, set(), Counter()
    matched_members, rows = 0, 0
    with gzip.open(path, "rb") as stream, tarfile.open(fileobj=stream, mode="r|", bufsize=8 << 20) as archive:
        for member in archive:
            if not member.isfile() or Path(member.name).name != "yfcc100m_dataset":
                continue
            matched_members += 1
            if matched_members != 1 or member.size != MEMBER_BYTES:
                raise ValueError("Unexpected YFCC metadata member")
            with archive.extractfile(member) as table:
                for rows, line in enumerate(table, start=1):
                    if rows % 5_000_000 == 0:
                        progress("running", "流式核对 YFCC 原始逐图许可", rows, COMPLETE_ROWS, "索引行")
                    sep = line.find(b"\t", 0, 18)
                    photo = keys.get(line[:sep]) if sep > 0 else None
                    if photo is None:
                        continue
                    item, reason = license_record(line.rstrip(b"\r\n").split(b"\t"), photo, line)
                    if reason is not None:
                        conflicts.add(photo)
                        reasons[reason] += 1
                        continue
                    if photo in records and records[photo] != item:
                        conflicts.add(photo)
                        reasons["conflicting_repeated_source"] += 1
                    records[photo] = item
    if matched_members != 1 or rows != COMPLETE_ROWS:
        raise ValueError("YFCC source did not provide the complete 100 million records")
    return records, conflicts, dict(scanned_rows=rows, parsed_candidate_ids=len(records), excluded_conflict_ids=len(conflicts),
                                     conflict_observations=dict(reasons), count_semantics="Conflict observations count rows")
