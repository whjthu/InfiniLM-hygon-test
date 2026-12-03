"""Bind an admitted DiffSynth vision CSV to deterministic distributed updates."""

import csv
from functools import lru_cache
import json
from pathlib import Path
from random import Random

from data import digest, identity


class TrainingView:
    def __init__(self, release, expected_receipt_sha, split="train"):
        release = release.resolve(strict=True)
        receipt = release / "receipt.json"
        if digest(receipt) != expected_receipt_sha:
            raise ValueError("The DiffSynth CSV release has changed")
        data = json.loads(receipt.read_bytes())
        if data["format"] != "diffsynth-image-prompt-csv" or split not in {"train", "dev"}:
            raise ValueError("A training process can open only the admitted training and development views")
        self.root = Path(data["data_root"]).resolve(strict=True)
        self.identity = expected_receipt_sha
        self.split = split
        admitted = release / "admitted.json"
        if digest(admitted) != data["admitted_sha256"]:
            raise ValueError("The admitted dataset no longer matches the CSV release")
        facts = json.loads(admitted.read_bytes())
        view = data["splits"][split]
        if view["file"] != f"{split}.csv":
            raise ValueError("Expected the CSV file for the selected split")
        self.csv = release / view["file"]
        if digest(self.csv) != view["sha256"]:
            raise ValueError("The pinned CSV bytes differ")
        with self.csv.open(encoding="utf-8", newline="") as stream:
            roster = list(csv.DictReader(stream))
        self.samples = facts[split]
        if (facts["data_root"] != str(self.root) or facts["manifest_sha256"] != data["manifest_sha256"]
                or len(self.samples) != len(roster) or len(roster) != view["rows"] or not roster
                or len({row["id"] for row in self.samples}) != len(self.samples)):
            raise ValueError("The admitted dataset identities or row count differ")
        for row, pin in zip(roster, self.samples, strict=True):
            path = Path(pin["file"])
            if (path.is_absolute() or ".." in path.parts
                    or row != {"image": pin["file"], "prompt": pin["caption"]}):
                raise ValueError("The CSV order or the original caption differs")

    def open_native(self, height, width):
        from diffsynth.core import UnifiedDataset

        return UnifiedDataset(
            base_path=str(self.root), metadata_path=str(self.csv), data_file_keys=("image",),
            main_data_operator=UnifiedDataset.default_image_operator(
                base_path=str(self.root), height=height, width=width,
                height_division_factor=16, width_division_factor=16,
            ),
        )

    def sample(self, dataset, index, height, width):
        record = self.samples[index]
        image = (self.root / record["file"]).resolve(strict=True)
        if not image.is_relative_to(self.root) or digest(image) != record["sha256"]:
            raise ValueError(f"Pinned training image bytes differ for {record['id']}")
        observed = dataset[index]
        native_image = observed["image"]
        if (native_image.mode != "RGB" or native_image.size != (width, height)
                or observed["prompt"] != record["caption"]):
            raise ValueError("The actual native decoder or prompt disagrees with the frozen boundary")
        return observed, {"id": record["id"], "image_sha256": record["sha256"]}


class ExposureSchedule:
    def __init__(self, *, count, world, accumulation, seed, receipt_sha, dataset_identity):
        if min(count, world, accumulation) <= 0:
            raise ValueError("A schedule requires a non-empty dataset and positive distributed batch")
        self.count = count
        self.world = world
        self.accumulation = accumulation
        self.seed = seed
        self.batch = world * accumulation
        self.contract = {
            "algorithm": "epoch-shuffle-rank-interleave-v1", "count": count, "world": world,
            "accumulation": accumulation, "seed": seed,
            "receipt_sha256": receipt_sha, "dataset_identity": dataset_identity,
        }

    @lru_cache(maxsize=4)
    def permutation(self, epoch):
        order = list(range(self.count))
        Random(identity([self.seed, epoch])).shuffle(order)
        return tuple(order)

    def shard(self, update, rank):
        if update < 0 or not 0 <= rank < self.world:
            raise ValueError("Update or rank is out of range")
        start = update * self.batch + rank
        exposures = range(start, start + self.batch, self.world)
        offsets = [divmod(position, self.count) for position in exposures]
        return tuple(self.permutation(epoch)[offset] for epoch, offset in offsets)

    def checkpoint_cursor(self, completed_updates):
        if completed_updates < 0:
            raise ValueError("Checkpoint update must be non-negative")
        return {"schedule": self.contract, "global_step": completed_updates,
                "next_exposure": completed_updates * self.batch}

    def restore_cursor(self, metadata):
        step = metadata["global_step"]
        if metadata != self.checkpoint_cursor(step):
            raise ValueError("Checkpoint resume changes data, topology or the accumulation boundary")
        return step
