"""Run the reviewed Open Images geometry builder on a zero-device Slurm step."""

from argparse import ArgumentParser
from hashlib import sha256
import hashlib
import json
import os
from pathlib import Path
import subprocess


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def emit(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write("\n")


def legacy_file_digest(stream, algorithm):
    value = hashlib.new(algorithm)
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        value.update(chunk)
    return value


def execute(project, claim_path):
    import socket
    from PIL import __version__ as pillow

    claim = json.loads(claim_path.read_bytes())
    node = socket.gethostname().split(".")[0]
    step_id = os.environ["SLURM_STEP_ID"]
    if os.environ["SLURM_JOB_ID"] != claim["parent"] or not step_id.isdecimal() or node != claim["node"]:
        raise ValueError("Slurm compute identity differs")
    if any(os.environ.get(key) for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")):
        raise ValueError("Expected the zero-device runtime")
    stage = claim_path.parent
    for name, value in claim["source_sha256"].items():
        if digest(stage / name) != value:
            raise ValueError(f"Reviewed builder bytes changed: {name}")
    fs = subprocess.check_output(["findmnt", "-T", str(project), "-n", "-o", "FSTYPE"],
                                 text=True, timeout=8).strip()
    if fs not in {"afs", "openafs", "nfs", "nfs4"}:
        raise ValueError("Archive must be on shared storage")
    base = project / "datasets/domain-public-v1/yfcc100m-flickr-license-archive"
    receipt_path = base / "receipt.json"
    if digest(receipt_path) != claim["archive_receipt_sha256"]:
        raise ValueError("YFCC acquisition receipt differs")
    receipt = json.loads(receipt_path.read_bytes())
    archive = (base / receipt["path"]).resolve(strict=True)
    if (receipt["state"] != "complete" or receipt["sha256"] != claim["archive_content_sha256"]
            or not archive.is_relative_to(base)
            or archive.stat().st_size != claim["archive_bytes"]):
        raise ValueError("YFCC source is missing or incomplete")
    with archive.open("rb") as stream:
        if stream.read(2) != b"\x1f\x8b":
            raise ValueError("Pinned YFCC archive is not gzip")
    # The frozen source imports hashlib.file_digest, introduced in Python 3.11.
    patched = not hasattr(hashlib, "file_digest")
    if patched:
        hashlib.file_digest = legacy_file_digest
    try:
        import freeze_open_images_minicpm_geometry as builder
    finally:
        if patched:
            del hashlib.file_digest
    if builder.BATCHES != claim["candidate_manifest_sha256"]:
        raise ValueError("Candidate manifest identities differ")
    if claim.get("quarantine_candidate_conflicts"):
        from open_images_yfcc_index import scan

        def read_index(path, ids, progress):
            records, conflicts, evidence = scan(path, ids, progress)
            emit(stage / "index-evidence.json", evidence)
            return records, conflicts

        builder.scan_yfcc = read_index
    emit(stage / "compute-preflight.json", dict(slurm=claim["parent"]+"."+step_id, node=node,
                                               archive_bytes=archive.stat().st_size, pillow=pillow,
                                               stdlib_digest_compat=patched, cards=0, state="passed"))
    try:
        final = builder.run(project, wait_for_source=False)
    except Exception as error:
        builder.atomic_log(project / claim["control"], {"step": {
            "state": "failed", "name": "Open Images 逐图许可核验", "reason": str(error)[:220],
            "observed_at": builder.timestamp(), "slurm": claim["parent"] + "." + step_id}})
        raise
    emit(stage / "compute-summary.json", {key: final[key] for key in
         ("counts", "candidate_images", "original_records_found", "failures", "excluded", "target_shortfall",
          "formal_training_authorized", "version_id")})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("claim", type=Path)
    args = parser.parse_args()
    execute(args.project.resolve(strict=True), args.claim.resolve(strict=True))


if __name__ == "__main__":
    main()
