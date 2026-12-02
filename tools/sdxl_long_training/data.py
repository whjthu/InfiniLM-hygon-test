"""Freeze real SDXL captions and deterministically partition each optimizer batch."""

from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path


SPLITS = ("train", "dev", "test")


def digest(path):
    h = sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, value):
    temp = path.with_name("." + path.name + ".tmp")
    with temp.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, ensure_ascii=False, sort_keys=True, allow_nan=False)
        file.write("\n")
    temp.replace(path)


def admit(root, source, manifest_sha, scope, output, *, mask_required=False):
    """Verify once on the host, preserve the image identities for worker reads."""
    if digest(source) != manifest_sha:
        raise ValueError("Candidate dataset manifest changed")
    from PIL import Image

    dataset = {split: [] for split in SPLITS}
    links, image_splits, seen_ids, paths = {}, {}, set(), {}
    root = root.resolve(strict=True)
    for row in rows(source):
        split, group, ident = (row[field] for field in ("split", "group", "id"))
        if (not all(isinstance(x, str) and x.strip() for x in
                    (group, ident, row["caption"], row["source"], row["license"]))
                or split not in dataset or ident in seen_ids or links.setdefault(group, split) != split):
            raise ValueError("Duplicate row, invalid text or a group leaking across splits")
        seen_ids.add(ident)
        name = Path(row["file"])
        image = (root / name).resolve(strict=True)
        if name.is_absolute() or ".." in name.parts or not image.is_relative_to(root):
            raise ValueError("Image is outside the exact data root")
        pin = paths.get(image)
        if pin is None:
            pin = digest(image)
            paths[image] = pin
            with Image.open(image) as data:
                width, height = data.size
                if not 0 < width * height <= 8192**2:
                    raise ValueError("Unexpected image geometry")
                data.verify()
        if pin != row["sha256"] or image_splits.setdefault(pin, split) != split:
            raise ValueError("Image pin changed or identical bytes occur in different splits")
        item = dict(id=ident, file=image.relative_to(root).as_posix(), group=group, sha256=pin, caption=row["caption"])
        if mask_required and split == "train":
            mask_name = Path(row["mask"])
            mask_path = (root / mask_name).resolve(strict=True)
            if mask_name.is_absolute() or ".." in mask_name.parts or not mask_path.is_relative_to(root):
                raise ValueError("Mask is outside the exact data root")
            mask_sha = digest(mask_path)
            if mask_sha != row["mask_sha256"]:
                raise ValueError("Frozen foreground mask bytes differ")
            with Image.open(image) as media, Image.open(mask_path, formats=("PNG",)) as mask:
                if mask.size != media.size or mask.convert("L").getextrema() != (0, 255):
                    raise ValueError("Expected a co-registered nontrivial foreground mask")
            item.update(mask=mask_path.relative_to(root).as_posix(), mask_sha256=mask_sha)
        dataset[split].append(item)
    counts = {split: {"rows": len(data), "groups": len({row["group"] for row in data}),
                      "images": len({row["sha256"] for row in data})} for split, data in dataset.items()}
    if scope in {"pilot", "long"}:
        min_training_images = 6000 if scope == "long" else 2000
        if (counts["train"]["images"] < min_training_images or counts["train"]["groups"] < 300
                or min(counts["dev"]["images"], counts["test"]["images"]) < 128):
            raise ValueError(f"{scope} requires {min_training_images} independent training images and separate dev/test: {counts}")
    elif scope != "smoke" or counts["train"]["images"] < 8:
        raise ValueError("A smoke needs at least 8 real source images")
    if len({row["sha256"] for row in dataset["train"]}) != len(dataset["train"]):
        raise ValueError("Training baseline uses one pinned caption per unique image")
    admitted = dict(schema=1, scope=scope, data_root=str(root), manifest_sha256=manifest_sha, counts=counts,
                    **dataset)
    write(output, admitted)
    return admitted


class Batches:
    """Define one global input sequence independently of rank topology."""

    def __init__(self, size, batch, seed):
        if size < batch or batch < 1:
            raise ValueError("At least one complete unique global batch is required")
        self.size = size
        self.batch = batch
        self.seed = seed
        self.steps_per_epoch = size // batch

    @lru_cache(maxsize=2)
    def order(self, epoch):
        return sorted(range(self.size), key=lambda n: identity([self.seed, epoch, n]))

    def global_batch(self, step):
        if type(step) is not int or step < 0:
            raise ValueError("Invalid optimizer cursor")
        epoch, offset = divmod(step, self.steps_per_epoch)
        start = offset * self.batch
        return self.order(epoch)[start:start + self.batch]

    def local_samples(self, step, rank, world):
        if self.batch % world or not 0 <= rank < world:
            raise ValueError("Ranks must divide effective batch exactly")
        batch = self.global_batch(step)
        return tuple((slot, batch[slot]) for slot in range(rank, self.batch, world))


def sample_seeds(seed, step, slot):
    return tuple(int(identity([seed, step, slot, domain])[:15], 16)
                 for domain in ("latent", "noise", "timestep"))


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("data_root", "manifest", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--manifest-sha", required=True)
    parser.add_argument("--scope", choices=("smoke", "pilot", "long"), required=True)
    parser.add_argument("--mask-required", action="store_true")
    args = parser.parse_args()
    result = admit(args.data_root, args.manifest, args.manifest_sha, args.scope, args.output, mask_required=args.mask_required)
    print(json.dumps(result["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
