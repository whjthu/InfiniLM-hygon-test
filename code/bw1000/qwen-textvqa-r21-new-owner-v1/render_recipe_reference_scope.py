"""Resolve the strict native reference from the actual training capture directory."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from render_writable_dataset_cache import rewrite_member


PREVIOUS = "ccaa521496907e5e4b65e060a560283ed27c2000b0ac79a46abac486fde40431"
BEFORE = "recipe_native_rows(cache.parent)"
AFTER = 'recipe_native_rows(Path(os.environ["FIRST_UPDATE_CAPTURE"]).parent)'


def render(raw):
    return rewrite_member(raw, PREVIOUS, "trainer/street_updates.py", BEFORE, AFTER)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    packet, manifest = render(args.source.read_bytes())
    with args.destination.open("xb") as out:
        out.write(packet)
    print(json.dumps(dict(packet_SHA256=sha256(packet).hexdigest(), source_manifest_SHA256=manifest), sort_keys=True))
