"""Bind Qwen batch validation to independently encoded inputs from the original recipe."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from render_writable_dataset_cache import rewrite_member


V10 = "75bf2c52790d3f9da856e078d3b9d5bf9bc2f18929594d530f2ff7d785c4f20c"
WITNESS = "trainer/street_updates.py"
ORIGINAL = '            self.index=fingerprints(native_report(Path(NATIVE_OUT)),dataset_rows(dataset,dataset.parent/"MEDIA_PINS.json"))'
BOUND = '''            self.index = fingerprints(recipe_native_rows(cache.parent),
                                      dataset_rows(dataset, dataset.parent / "MEDIA_PINS.json"))'''
REFERENCE = '''def recipe_native_rows(run):
    need(os.environ.get("MAX_PIXELS") == "262144" and os.environ.get("IMAGE_MAX_TOKEN_NUM") == "256",
         "EXACT_ORIGINAL_QWEN_IMAGE_TOKEN_BUDGET")
    path = run / "runtime-recipe-row-fingerprints.json"
    report = json.loads(read(path, 10442,
        "6dac0ea142dd123cabbd06e485b3342285178e3adb27ef1da2746fdcf8fad7fd", 10442))
    need(report["schema"] == 1 and report["processed"] == ROWS
         and report["dataset_SHA256"] == DATA_SHA
         and report["inherited_recipe_MAX_PIXELS"] == "262144"
         and report["effective_IMAGE_MAX_TOKEN_NUM"] == "256",
         "EXACT_FROZEN_RECIPE_NATIVE_ROW_FINGERPRINTS")
    return report["rows"]


'''


def render(raw):
    if sha256(raw).hexdigest() != V10:
        raise ValueError("Expected the exact published Qwen v10 packet")
    with ZipFile(BytesIO(raw)) as archive:
        before = archive.read(WITNESS).decode()
    anchor = 'def install_complete_epoch_loader(trainer):'
    if before.count(ORIGINAL) != 1 or before.count(anchor) != 1:
        raise ValueError("Expected the original Qwen native reference boundary")
    after = before.replace(anchor, REFERENCE + anchor, 1).replace(ORIGINAL, BOUND, 1)
    return rewrite_member(raw, V10, WITNESS, before, after)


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
