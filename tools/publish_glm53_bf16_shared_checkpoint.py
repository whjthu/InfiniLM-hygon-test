"""Expose a verified 282-shard checkpoint only after every durable archive receipt exists."""

from argparse import ArgumentParser
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory


CONTROL = Path("control/glm53-official-bf16-r1")
TARGET = Path("datasets/models/GLM-5.3-BF16")
REVISION = "abf42e6c0e53bc29a875511301e7b7fcd220315b"
CANONICAL_SHA = "e80857877b84bf21e90678fc0369dea39959c6f615c55a58359db4746fc073c4"
SMALL_FILES_RECEIPT = "33d315b357a06a64d4be571d93e3dac94572c9bb4b9d8231e937e34c94c98b4f"
OFFICIAL_CONTROL_FILES = {
    "config.json": "ca8f2f47b07919a514c0ca223dc2ea2bc7445afaa5ac76c013a3784e096426ca",
    "model.safetensors.index.json": "5fd47a926aefce0f2c917f42523e5e0f3c87e23e389e767c3681536a62f5cf5e",
    "LICENSE": "96e1622099fc9d6b70c9760f007d99e66d7497eec636b63c60fe208401e9170c",
}


def file_pin(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Checkpoint metadata changed: {path.name}")
    return raw


def is_regular(path, size):
    st = path.lstat()
    return stat.S_ISREG(st.st_mode) and st.st_size == size


def inspect(project):
    meta = project / CONTROL / "publisher-metadata"
    canonical = json.loads(file_pin(meta / "shard-download-manifest.json", CANONICAL_SHA))
    if len(canonical["assets"]) != 282 or canonical["revision"] != REVISION:
        raise ValueError("Canonical download roster changed")
    archive = project / TARGET / ".archive-abf42e6c-v1"
    done, partial, bad = {}, {}, {}
    for asset in canonical["assets"]:
        asset_dir = archive / asset["id"]
        complete = asset_dir / asset["filename"]
        unfinished = asset_dir / "object.partial"
        receipt = asset_dir / "receipt.json"
        if not complete.exists():
            if unfinished.is_file() and not unfinished.is_symlink():
                partial[asset["id"]] = unfinished.stat().st_size
            continue
        if not receipt.is_file() or receipt.is_symlink():
            bad[asset["id"]] = "missing valid receipt"
            continue
        raw = receipt.read_bytes()
        evidence = json.loads(raw)
        source = evidence.get("source", {})
        if (not is_regular(complete, asset["bytes"]) or evidence.get("state") != "complete"
                or evidence.get("bytes") != asset["bytes"] or evidence.get("sha256") != asset["sha256"]
                or evidence.get("verified") != "publisher_sha256"
                or any(source.get(key) != asset[key] for key in ("filename", "sha256", "id", "bytes"))):
            bad[asset["id"]] = "file or publisher receipt identity differs"
            continue
        done[asset["id"]] = (complete, asset["bytes"], asset["sha256"], sha256(raw).hexdigest())
    state = dict(verified_shards=len(done), expected_shards=282, verified_bytes=sum(v[1] for v in done.values()),
                 expected_shard_bytes=canonical["shard_file_bytes"], partial_shards=len(partial),
                 durable_partial_bytes=sum(partial.values()), partial_by_asset=partial, invalid_completed=bad)
    return state, done


def publish(project):
    state, done = inspect(project)
    if len(done) != state["expected_shards"] or state["verified_bytes"] != state["expected_shard_bytes"]:
        raise ValueError("Checkpoint still lacks fully verified weight shards")
    control = project / CONTROL
    target = project / TARGET / REVISION
    files = {
        name: (control / "publisher-metadata" / name, pin)
        for name, pin in OFFICIAL_CONTROL_FILES.items()
    }
    small = control / "runtime-small-files-v1"
    small_files = json.loads(file_pin(small / "receipt.json", SMALL_FILES_RECEIPT))
    if set(small_files) != {"chat_template.jinja", "generation_config.json", "tokenizer.json", "tokenizer_config.json"}:
        raise ValueError("Runtime metadata files differ from the frozen official set")
    files.update({name: (small / name, record["sha256"]) for name, record in small_files.items()})
    with (target.parent / ".publish-abf42e6c.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if target.exists():
            raise FileExistsError("The consumer root already exists")
        with TemporaryDirectory(dir=target.parent, prefix=".publish-glm53-bf16-") as work:
            pending = Path(work) / REVISION
            pending.mkdir(mode=0o700)
            for name, (source, pin) in files.items():
                file_pin(source, pin)
                os.link(source, pending / name, follow_symlinks=False)
            items = {}
            for source, length, pin, receipt_hash in done.values():
                if not is_regular(source, length):
                    raise ValueError(f"Verified source changed before publication: {source.name}")
                alias = pending / source.name
                os.link(source, alias, follow_symlinks=False)
                if not is_regular(alias, length) or not source.samefile(alias):
                    raise ValueError(f"Archive identity mismatch after linking: {source.name}")
                items[alias.name] = dict(bytes=length, sha256=pin, verified_archive_receipt_sha256=receipt_hash)
            receipt = dict(revision=REVISION, canonical_manifest_sha256=CANONICAL_SHA,
                           official_metadata={name: pin for name, (_, pin) in files.items()}, shards=items,
                           verified_shards=len(items), verified_weight_bytes=state["verified_bytes"])
            with (pending / "snapshot-manifest.json").open("x", encoding="utf8") as f:
                json.dump(receipt, f, sort_keys=True, allow_nan=False)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            pending.rename(target)
    raw = (target / "snapshot-manifest.json").read_bytes()
    return dict(**state, model_root=target.relative_to(project).as_posix(), snapshot_sha256=sha256(raw).hexdigest())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "publish"))
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    report = inspect(project)[0] if args.action == "inspect" else publish(project)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
