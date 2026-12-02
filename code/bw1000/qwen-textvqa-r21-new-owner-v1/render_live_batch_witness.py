"""Observe native GPU batches while retaining the original input and update gates."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from render_writable_dataset_cache import rewrite_member


V9 = "fc3ef25f8a4a23da425d89bf3354e6aa5b8f61b9bcad5005a82827e96f3bb634"
WITNESS = "trainer/street_updates.py"

TRACE = '''def write_batch_trace(stage, feature):
    """Persist lengths and hashes of the three decision fields, never raw inputs."""
    row = {"stage": stage, "rank": int(os.environ["LOCAL_RANK"]), "pid": os.getpid()}
    for name in ("input_ids", "labels", "image_grid_thw"):
        value = feature.get(name)
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().tolist()
        if name == "image_grid_thw" and isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
            value = value[0]
        if value is None:
            row[name] = None
        else:
            row[name] = {"length": len(value), "sha256": pin(value)}
    trace = Path(os.environ["FIRST_UPDATE_CAPTURE"]) / "batch-boundary"
    trace.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = trace / ("%s-rank%02d-pid%d.jsonl" % (stage, row["rank"], row["pid"]))
    fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    try:
        raw = (json.dumps(row, sort_keys=True, allow_nan=False) + "\\n").encode()
        need(os.write(fd, raw) == len(raw), "COMPLETE_NATIVE_BATCH_TRACE_WRITE")
    finally:
        os.close(fd)


def write_flat_trace(stage, batch):
    try:
        ids, labels, grid = flattened(batch)
    except (KeyError, ValueError):
        write_batch_trace(stage + "-raw-shape", batch)
    else:
        write_batch_trace(stage, {"input_ids": ids, "labels": labels, "image_grid_thw": grid})


class NativeBatchTraceCollator:
    def __init__(self, inner):
        self.inner = inner
        self.remaining = 2

    def __call__(self, features):
        record = self.remaining > 0
        if record:
            self.remaining -= 1
            for item in features:
                write_batch_trace("collator-input", item)
        batch = self.inner(features)
        if record:
            write_flat_trace("collator-output", batch)
        return batch


'''

LOADER = '        return Trainer.get_train_dataloader(self)'
TRACED_LOADER = '''        original_collator = self.data_collator
        self.data_collator = NativeBatchTraceCollator(original_collator)
        try:
            return Trainer.get_train_dataloader(self)
        finally:
            self.data_collator = original_collator'''

STEP = '            row=identify(self.index,*flattened(inputs))'
TRACED_STEP = '''            if not self.events:
                write_flat_trace("trainer-input", inputs)
            row=identify(self.index,*flattened(inputs))'''


def render(raw):
    if sha256(raw).hexdigest() != V9:
        raise ValueError("Expected the exact published Qwen v9 packet")
    with ZipFile(BytesIO(raw)) as archive:
        before = archive.read(WITNESS).decode()
    after = before
    changes = (
        ('from evidence import (DATASET,', 'from evidence import (pin, DATASET,'),
        ('def install_complete_epoch_loader(trainer):', TRACE + 'def install_complete_epoch_loader(trainer):'),
        (LOADER, TRACED_LOADER),
        (STEP, TRACED_STEP),
    )
    for original, replacement in changes:
        if after.count(original) != 1:
            raise ValueError("Expected exactly one Qwen batch observation boundary")
        after = after.replace(original, replacement, 1)
    return rewrite_member(raw, V9, WITNESS, before, after)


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
