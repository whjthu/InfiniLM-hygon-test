"""Prepare or check immutable source assets directly on remote shared storage."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import urlopen
from hashlib import sha256
from shutil import disk_usage
import json
import os

from training_pipeline_contracts import artifact, digest, need, need_shared_storage, read_json, relative_file


def prepare_asset(root, expected, fetch):
    record = {key: expected[key] for key in ("path", "sha256", "bytes")}
    target = relative_file(root, record["path"], exists=False)
    need(target.parent.is_dir(), "Create the project shared asset directory before acquisition")
    need_shared_storage(target.parent)
    if target.exists():
        need_shared_storage(artifact(root, record))
        return record
    need(fetch, "Frozen asset absent from project shared storage")
    need(digest(record["sha256"]) and type(record["bytes"]) is int and record["bytes"] > 0, "Missing frozen asset size/hash")
    need(disk_usage(target.parent).free >= record["bytes"], "Insufficient shared storage for this asset")
    url = expected["url"]
    need(urlsplit(url).scheme == "https", "Acquisition source needs HTTPS")
    with NamedTemporaryFile(dir=target.parent, prefix=".asset-", delete=False) as file:
        temp = Path(file.name)
        try:
            hasher = sha256()
            remaining = record["bytes"]
            with urlopen(url, timeout=30) as response:
                need(urlsplit(response.geturl()).scheme == "https", "Asset redirected to an untrusted protocol")
                while chunk := response.read(min((1 << 20), remaining + 1)):
                    remaining -= len(chunk)
                    need(remaining >= 0, "Asset exceeded expected length")
                    hasher.update(chunk)
                    file.write(chunk)
            need(remaining == 0 and hasher.hexdigest() == record["sha256"], "Asset length or digest differs")
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            file.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        try:
            os.link(temp, target)
        except FileExistsError:
            artifact(root, record)
    finally:
        temp.unlink(missing_ok=True)
    return record


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--shared-root", "--afs-root", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    options = parser.parse_args()
    root = options.shared_root.resolve(strict=True)
    need_shared_storage(root)
    plan = read_json(options.manifest)
    need(set(plan) == {"dataset", "weights"}, "Expected dataset and weights entries")
    output = {}
    seen = set()
    for kind, entries in plan.items():
        need(isinstance(entries, list) and entries, f"Empty {kind} manifest")
        output[kind] = []
        for entry in entries:
            path = relative_file(root, entry["path"], exists=False)
            need(path not in seen, "Duplicate asset destination")
            seen.add(path)
            output[kind].append(prepare_asset(root, entry, options.fetch))
    print(json.dumps(output, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
