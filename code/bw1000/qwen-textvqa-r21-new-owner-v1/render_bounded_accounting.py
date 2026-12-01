"""Derive a Qwen v5 packet whose accounting reads only the fixed owner epoch."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


V5 = "a29f8cb39573678c98f1d0bebcb77ebec36e92d218366cc605a6dd89b9ba3939"
QUERY = '    for raw in query_scheduler("sacct","-nP","-j",intent["parent"],"-o",COLUMNS):'


def digest(raw):
    return sha256(raw).hexdigest()


def render(raw):
    if digest(raw) != V5:
        raise ValueError("Expected the exact published Qwen v5 packet")
    with ZipFile(BytesIO(raw)) as archive:
        sources = {info.filename: archive.read(info) for info in archive.infolist()}
        entries = archive.infolist()
    manifest = json.loads(sources["PACKET.json"])
    owner = sources["owner.py"].decode()
    if owner.count(QUERY) != 1 or owner.count("import argparse\n") != 1:
        raise ValueError("Expected single original accounting query and imports")
    owner = owner.replace("import argparse\n", "import argparse\nfrom datetime import datetime, timezone\n", 1)
    owner = owner.replace(QUERY, '''    begin = datetime.fromtimestamp(intent["epoch"] - 300, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    end = datetime.fromtimestamp(intent["deadline"] + 2, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    for raw in query_scheduler("sacct","-nP","-j",intent["parent"],"-S",begin,"-E",end,"-o",COLUMNS):''', 1)
    compile(owner, "owner.py", "exec")
    sources["owner.py"] = owner.encode()
    manifest["files"]["owner.py"] = {"bytes": len(sources["owner.py"]), "SHA256": digest(sources["owner.py"])}
    raw_manifest = (json.dumps(manifest, sort_keys=True, ensure_ascii=False, allow_nan=False,
                               separators=(",", ":")) + "\n").encode()
    sources["PACKET.json"] = raw_manifest
    result = BytesIO()
    with ZipFile(result, "w", compression=ZIP_DEFLATED) as archive:
        for item in entries:
            archive.writestr(item, sources[item.filename])
    return result.getvalue(), digest(raw_manifest)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    packet, manifest_sha = render(args.source.read_bytes())
    with args.destination.open("xb") as stream:
        stream.write(packet)
    print(json.dumps(dict(packet_SHA256=digest(packet), source_manifest_SHA256=manifest_sha), sort_keys=True))
