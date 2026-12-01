"""Pass the live Swift trainer's checkpointing method to the existing validator."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from render_writable_dataset_cache import rewrite_member


V7 = "2f4487f8591b4092fd2bc04cd4ebc890e1262ad7badf1d7f2d25687c90345e89"
WITNESS = "trainer/street_updates.py"
BEFORE = "            self.named,frozen=validate_native_recipe(model,args,binding)\n"
AFTER = """            self.named, frozen = validate_native_recipe(
                model, args, binding,
                checkpointing_method=self.trainer._prepare_gradient_checkpointing,
            )
"""


def render(raw):
    return rewrite_member(raw, V7, WITNESS, BEFORE, AFTER)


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
