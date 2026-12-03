"""Bind all GLM-5.3 BF16 shard extents and SHA-256 to its official Hub revision."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re


MODEL = "zai-org/GLM-5.3-BF16"
REVISION = "abf42e6c0e53bc29a875511301e7b7fcd220315b"
BASE = f"https://huggingface.co/{MODEL}/resolve/{REVISION}"
CONFIG = "ca8f2f47b07919a514c0ca223dc2ea2bc7445afaa5ac76c013a3784e096426ca"
INDEX = "5fd47a926aefce0f2c917f42523e5e0f3c87e23e389e767c3681536a62f5cf5e"
LICENSE = "96e1622099fc9d6b70c9760f007d99e66d7497eec636b63c60fe208401e9170c"
NAME = re.compile(r"model-([0-9]{5})-of-00282\.safetensors")
PIN = re.compile(r"[a-f0-9]{64}")


def digest(data):
    return sha256(data).hexdigest()


def bind(hub, config, index, license_file):
    if (digest(config), digest(index), digest(license_file)) != (CONFIG, INDEX, LICENSE):
        raise ValueError("The official config, index or license disagrees with the fixed revision")
    metadata = json.loads(hub)
    if (metadata["sha"] != REVISION or metadata.get("id", metadata.get("modelId")) != MODEL
            or metadata.get("private") is not False or metadata.get("gated") is not False):
        raise ValueError("Expected the exact public publisher model and commit")
    ix = json.loads(index)
    mapping = ix["weight_map"]
    if len(mapping) != 59585 or ix["metadata"]["total_size"] != 1506659919872:
        raise ValueError("Original checkpoint index extent changed")
    shards = {}
    for record in metadata["siblings"]:
        name = record["rfilename"]
        if not name.endswith(".safetensors"):
            continue
        match = NAME.fullmatch(name)
        part = record["lfs"]
        size = record["size"]
        pin = part["sha256"]
        if (match is None or name in shards or type(size) is not int or not 0 < size <= 8 * (1 << 30)
                or part["size"] != size or PIN.fullmatch(pin) is None):
            raise ValueError(f"Unpinned or inconsistent publisher shard {name}")
        shards[name] = dict(id="glm53-bf16-" + match[1], filename=name, bytes=size, max_bytes=size,
                            sha256=pin, url=BASE + "/" + name, allowed_hosts=["cas-bridge.xethub.hf.co",
                                                                             "cdn-lfs.huggingface.co"])
    expected = {f"model-{i:05}-of-00282.safetensors" for i in range(1, 283)}
    if shards.keys() != expected or set(mapping.values()) != expected:
        raise ValueError("Hub LFS files and index do not identify the same 282 contiguous shards")
    objects = [shards[name] for name in sorted(expected)]
    if sum(part["bytes"] for part in objects) != 1506667387408:
        raise ValueError("Official total including shard headers changed")
    return dict(schema=1, model=MODEL, revision=REVISION, assets=objects,
                hub_metadata_sha256=digest(hub), index_sha256=INDEX, config_sha256=CONFIG,
                license_sha256=LICENSE, tensor_payload_bytes=ix["metadata"]["total_size"],
                shard_file_bytes=sum(part["bytes"] for part in objects), mapped_tensors=len(mapping))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.metadata
    data = bind(*( (source / name).read_bytes() for name in
                  ("official-hub.json", "config.json", "model.safetensors.index.json", "LICENSE")))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
