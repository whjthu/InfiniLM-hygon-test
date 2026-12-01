"""Give the exact Qwen v6 trainer a private datasets cache on the shared filesystem."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


V6 = "2fd510fd549021bb8dcdac75ee22d14e0e14f360815be8cdeab804e41475a5cf"
NATIVE_ENTRY = "trainer/native_entry.py"
ENVIRONMENT = '        env=compute_environment(os.environ,launch["environment_overrides"])\n'
CACHE = '''        cache = root / "dataset-cache"
        cache.mkdir(mode=0o700)
        env["MODELSCOPE_CACHE"] = str(cache)
        env["HF_DATASETS_CACHE"] = str(cache / "datasets")
'''


def render(raw):
    return rewrite_member(raw, V6, NATIVE_ENTRY, ENVIRONMENT, ENVIRONMENT + CACHE)


def rewrite_member(raw, packet_sha, member, before, after):
    if sha256(raw).hexdigest() != packet_sha:
        raise ValueError("Expected the exact published Qwen packet")
    with ZipFile(BytesIO(raw)) as archive:
        entries = archive.infolist()
        manifest = json.loads(archive.read("PACKET.json"))
        source = archive.read(member).decode()
        if source.count(before) != 1:
            raise ValueError(f"Expected a single change boundary in {member}")
        source = source.replace(before, after, 1)
        compile(source, member, "exec")
        source_bytes = source.encode()
        manifest["files"][member] = {
            "bytes": len(source_bytes), "SHA256": sha256(source_bytes).hexdigest(),
        }
        manifest_bytes = (json.dumps(manifest, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                     separators=(",", ":")) + "\n").encode()
        updates = {"PACKET.json": manifest_bytes, member: source_bytes}
        result = BytesIO()
        with ZipFile(result, "w", compression=ZIP_DEFLATED) as output:
            for entry in entries:
                raw_entry = updates[entry.filename] if entry.filename in updates else archive.read(entry)
                output.writestr(entry, raw_entry)
    return result.getvalue(), sha256(manifest_bytes).hexdigest()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    packet, manifest_sha = render(args.source.read_bytes())
    with args.destination.open("xb") as stream:
        stream.write(packet)
    print(json.dumps(dict(packet_SHA256=sha256(packet).hexdigest(),
                          source_manifest_SHA256=manifest_sha), sort_keys=True))
