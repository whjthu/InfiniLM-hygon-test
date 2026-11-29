"""Bind the three actual ratchet views to the native ImageFolder and update witness."""

from hashlib import sha256
from io import BytesIO
import json


IMAGES = {
    "view-00-rgb.png": (4372, "1c52c371d7406be2fda062383b8a5ddd303a9cd1756b64589f39036da44b4631"),
    "view-01-rgb.png": (4762, "2dfe127199706a25910d97297fc9bfda4058b14096764f7d75a47e8571b39f76"),
    "view-02-rgb.png": (4335, "db14b52720c1c1dbdcf9510e8cd52afb072016c2cc43a05f0bc5a8ec4415050c"),
}
METADATA = (330, "d7373fbc49de2e5f6c03794c875b0078c28c6dd823e9350083146056a4c7afc0")
CAPTION = "6560d18fd22e41b5a61833b04cd9a45c9b94701cb8d0439de10bbf6f468cbb05"
CACHE = (685288, "0b71c9a01a963f49f1a8c7561647c35ec576fd3c94b99e1b2909fc5e826fb058")


def read(path, expected):
    size, digest = expected
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular ratchet input")
    with path.open("rb") as handle:
        raw = handle.read(size + 1)
    if len(raw) != size or sha256(raw).hexdigest() != digest:
        raise ValueError("Pinned ratchet input differs")
    return raw


def dataset(source, target):
    from PIL import Image

    if {p.name for p in source.iterdir()} != set(IMAGES) | {"metadata.jsonl"}:
        raise ValueError("Unexpected ratchet source members")
    meta = read(source / "metadata.jsonl", METADATA)
    rows = [json.loads(line) for line in meta.splitlines()]
    if [r["file_name"] for r in rows] != list(IMAGES) or any(
        set(r) != {"file_name", "text"} or sha256(r["text"].encode()).hexdigest() != CAPTION for r in rows
    ):
        raise ValueError("Frozen ratchet caption or row order differs")
    target.mkdir(mode=0o700)
    for name, expected in IMAGES.items():
        raw = read(source / name, expected)
        with Image.open(BytesIO(raw)) as image:
            if (image.format, image.mode, image.size) != ("PNG", "RGB", (256, 256)):
                raise ValueError("Invalid frozen SDXL RGB image")
            image.load()
        with (target / name).open("xb") as stream:
            stream.write(raw)
    with (target / "metadata.jsonl").open("xb") as stream:
        stream.write(meta)


def match_native_view(directory, pixels, transform, equal):
    from PIL import Image

    matches = []
    for name, expected in IMAGES.items():
        with Image.open(BytesIO(read(directory / name, expected))) as image:
            if equal(pixels, transform(image.convert("RGB"))[None]):
                matches.append(name)
    if len(matches) != 1:
        raise ValueError("The native training image did not match exactly one frozen ratchet view")
    return matches[0]
