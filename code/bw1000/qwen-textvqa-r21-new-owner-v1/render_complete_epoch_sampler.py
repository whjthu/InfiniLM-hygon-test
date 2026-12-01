"""Use the real stock padded Trainer loader for the frozen fresh Qwen trial."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from render_writable_dataset_cache import rewrite_member


V8 = "2fc1f6bdc7be8247bc5b5226a8f8c295e05beb28e61fb7c36cd1c4ebae59436f"
WITNESS = "trainer/street_updates.py"
ANCHOR = "class NativeFirstUpdates(TrainerCallback):"
BOUND_LOADER = '''def install_complete_epoch_loader(trainer):
    from types import MethodType
    from swift.trainers.mixin import DataLoaderMixin
    from transformers import Trainer

    need(getattr(trainer.get_train_dataloader, "__func__", None) is DataLoaderMixin.get_train_dataloader
         and getattr(trainer._get_dataloader, "__func__", None) is Trainer._get_dataloader,
         "EXACT_SWIFT_TO_HF_FRESH_TRAINER_LOADER_REQUIRED")
    need("get_train_dataloader" not in vars(trainer), "SINGLE_INSTANCE_TRAINER_LOADER_REQUIRED")

    def complete_epoch_loader(self, skip_batches=0):
        need(skip_batches == 0, "COMPLETE_EPOCH_LOADER_REQUIRES_A_FRESH_START")
        return Trainer.get_train_dataloader(self)

    trainer.get_train_dataloader = MethodType(complete_epoch_loader, trainer)


'''
BEFORE = "        self.trainer=trainer\n        self.rank=int(os.environ[\"RANK\"])"
AFTER = "        self.trainer=trainer\n        install_complete_epoch_loader(trainer)\n        self.rank=int(os.environ[\"RANK\"])"


def render(raw):
    from io import BytesIO
    from zipfile import ZipFile

    if sha256(raw).hexdigest() != V8:
        raise ValueError("Expected the exact published Qwen v8 packet")
    with ZipFile(BytesIO(raw)) as archive:
        source = archive.read(WITNESS).decode()
    if source.count(ANCHOR) != 1 or source.count(BEFORE) != 1:
        raise ValueError("Expected one fresh-trial callback instance and constructor")
    modified = source.replace(ANCHOR, BOUND_LOADER + ANCHOR, 1).replace(BEFORE, AFTER, 1)
    return rewrite_member(raw, V8, WITNESS, source, modified)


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
