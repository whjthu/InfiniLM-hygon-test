"""Verify three frozen CC0 ratchet views through native datasets ImageFolder."""
import argparse
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import stat
import tempfile

ASSET, FAMILY = "ratchet_wrench", "wrenches"
VIEWS = tuple(f"view-{i:02d}-rgb.png" for i in range(3))
FILES = {*VIEWS, "metadata.jsonl"}
RAT = "9e237fb2c8fcda88556594ee5cd33f71cc177086125ee47f435686e7c52cc4b5"
OLD = "c1a5ed37c352ccf03f5a4ee9b4a3073e6b70dc8a63cdde1b960322b28efab472"
PLAN = "b4287b48cff81e86c740d446fa6314514f4102bad86f323dee6d83d679299dc4"
HOLDOUT = {"cassette_player", "vintage_electric_kettle", "vintage_telephone_wall_clock"}
DECODED_RGB = dict(zip(VIEWS, (
    "a6a80d098e85414dd0582273f99559583aa9d5dc769c89e2c435f41ab57564ec",
    "25100372f60b276e42a0ae044c249329db802a1308fb0a9c089333e3a7824933",
    "63b901a22981fcbc7fafebdd492c03e946259f6b0d52204acbb84540d936af02",
), strict=True))
METADATA = "d7373fbc49de2e5f6c03794c875b0078c28c6dd823e9350083146056a4c7afc0"
CAPTION = "A single worn metal ratchet wrench on a plain light gray background."


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def wire(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n").encode()


def read(path, cap, pin=None):
    start = path.lstat()
    need(path.resolve(strict=True) == path and stat.S_ISREG(start.st_mode) and 0 < start.st_size <= cap,
         "CANONICAL_BOUNDED_REGULAR_INPUT")
    signature = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)), "rb") as fp:
        before = os.fstat(fp.fileno())
        raw = fp.read(cap + 1)
        after = os.fstat(fp.fileno())
    need(signature(start) == signature(before) == signature(after) == signature(path.lstat())
         and len(raw) == start.st_size and (pin is None or digest(raw) == pin),
         "EXACT_STABLE_INPUT")
    return raw


def contract(args):
    ratchet = json.loads(read(args.catalogue, 32 << 10, RAT))
    old = json.loads(read(args.original_2766, 16 << 10, OLD))
    holdout = json.loads(read(args.holdout_plan, 16 << 10, PLAN))
    render = ratchet["ratchet_render"]
    admission = ratchet["source_files_and_atlas"][ASSET]["admission"]
    holdout_names = {row["family"] for row in holdout["samples"]}
    admitted_families = {ASSET, FAMILY}
    need(holdout_names == set(old["render"]["holdout_excluded"]) == HOLDOUT
         and admitted_families.isdisjoint(holdout_names), "TRAIN_ASSET_AND_FAMILY_OUTSIDE_EXACT_HOLDOUT")
    need(old["target"]["step"] == "1194900.2766" and old["target"]["zero_gres"] is True
         and old["target"]["actual_native_imagefolder_rows"] == 4 and old["target"]["loaded_provider"] == "5.0.0",
         "EXACT_PREVIOUS_NATIVE_IMAGEFOLDER_CONTRACT")
    need(ratchet["asset_license"] == admission["license"] == "CC0-1.0"
         and render["asset"] == admission["asset"] == ASSET and render["source_family"] == FAMILY
         and render["split_candidate"] == "train" and render["caption"] == CAPTION and len(render["views"]) == 3,
         "EXACT_RATCHET_TRAIN_ONLY_SOURCE")
    need(len({tuple(view["camera_direction"]) for view in render["views"]}) == len(VIEWS), "THREE_FIXED_DISTINCT_VIEWS")
    pins = {name: view["files"][name] for name, view in zip(VIEWS, render["views"], strict=True)}
    need(len({value["SHA256"] for value in pins.values()}) == len(VIEWS), "THREE_DISTINCT_FROZEN_RGB_FILES")
    metadata = b"".join(wire({"file_name": name, "text": CAPTION}) for name in VIEWS)
    need(digest(metadata) == METADATA, "EXACT_GENERATED_METADATA_DIGEST")
    return pins, metadata


def rgb_digest(raw):
    from PIL import Image
    with Image.open(io.BytesIO(raw), formats=("PNG",)) as image:
        need(image.format == "PNG" and image.mode == "RGB" and image.size == (256, 256)
             and getattr(image, "n_frames", 1) == 1, "EXACT_256_RGB_SINGLE_PNG")
        image.load()
        return digest(image.tobytes())


def files(root, pins):
    need(root.is_dir() and root.resolve(strict=True) == root, "CANONICAL_IMAGE_ROOT")
    values = {}
    for name, pin in pins.items():
        raw = read(root / name, 1 << 20, pin["SHA256"])
        need(len(raw) == pin["bytes"], "EXACT_FROZEN_RGB_EXTENT")
        values[name] = (raw, rgb_digest(raw))
    need(len({value[1] for value in values.values()}) == len(VIEWS), "THREE_DISTINCT_DECODED_RGB")
    return values


def verify_input(root, pins, metadata):
    need(root.is_dir() and root.resolve(strict=True) == root
         and {member.name for member in root.iterdir()} == FILES, "EXACT_THREE_RGB_AND_METADATA_MEMBERS")
    need(read(root / "metadata.jsonl", 4096) == metadata, "EXACT_ORDERED_NATIVE_CAPTION_METADATA")
    return files(root, pins)


def native_rows(dataset, image_feature, root, values):
    need(set(dataset.column_names) == {"image", "text"} and len(dataset.column_names) == 2 and len(dataset) == len(VIEWS)
         and str(dataset.split) == "train" and isinstance(dataset.features["image"], image_feature),
         "EXACT_NATIVE_IMAGEFOLDER_TRAIN_SCHEMA")
    encoded = dataset.cast_column("image", image_feature(decode=False))
    evidence = []
    for index, name in enumerate(VIEWS):
        raw, rgb = values[name]
        ref = encoded[index]
        path, embedded = ref["image"]["path"], ref["image"]["bytes"]
        need(type(path) is str and Path(path).name == name
             and ((embedded is None and Path(path).resolve(strict=True) == root / name) or embedded == raw)
             and ref["text"] == CAPTION, "EXACT_NATIVE_ROW_ORDER_FILE_AND_CAPTION")
        row = dataset[index]
        need(row["text"] == CAPTION, "EXACT_NATIVE_DECODED_CAPTION")
        with row["image"] as native:
            need(native.mode == "RGB" and native.size == (256, 256)
                 and digest(native.tobytes()) == rgb, "EXACT_NATIVE_DECODED_RGB")
        evidence.append({"index": index, "name": name, "file_SHA256": digest(raw),
                         "decoded_RGB_SHA256": rgb, "caption_SHA256": digest(CAPTION.encode())})
    return evidence


def native(args, pins, metadata):
    from socket import gethostname
    root = args.input
    need(os.name == "posix" and type(args.request) is str and re.fullmatch(r"[0-9a-f]{32}", args.request)
         and args.request != "ae669d303b204e93bf5e419225be27bb"
         and gethostname().split(".")[0] == args.node
         and os.environ.get("SLURM_JOB_ID") == args.parent
         and re.fullmatch(r"\d+", os.environ.get("SLURM_STEP_ID", ""))
         and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
         and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0")
         and all(os.environ.get(var) == "-1" for var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")),
         "EXACT_ZERO_GRES_SCOPE_AND_DEVICE_MASKS")
    need(bool(os.statvfs(root).f_flag & os.ST_RDONLY), "READ_ONLY_IMAGEFOLDER_MOUNT")
    values = verify_input(root, pins, metadata)
    need({name: value[1] for name, value in values.items()} == DECODED_RGB, "EXACT_INDEPENDENT_PIL_RGB_DIGESTS")
    with tempfile.TemporaryDirectory(prefix="sdxl-ratchet-hf-", dir=args.cache_parent) as private:
        cache = Path(private)
        os.environ.update(HF_HOME=str(cache), HF_DATASETS_CACHE=str(cache / "datasets"),
                          HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
        import datasets
        from datasets.packaged_modules.imagefolder.imagefolder import ImageFolder

        package = (args.provider_root / "datasets").resolve(strict=True)
        objects = {"load_dataset": datasets.load_dataset, "imagefolder": ImageFolder}
        need(datasets.__version__ == "5.0.0" and Path(datasets.__file__).resolve(strict=True) == package / "__init__.py",
             "EXACT_2766_NATIVE_DATASETS_RUNTIME_VERSION")
        providers = {}
        for name, fn in objects.items():
            provider = Path(inspect.getsourcefile(fn)).resolve(strict=True)
            need(provider.is_relative_to(package), "ACTUAL_PROVIDER_WITHIN_BOUND_RUNTIME")
            providers[name] = {"path": provider.relative_to(package).as_posix(),
                               "SHA256": digest(read(provider, 1 << 20))}
        ds = datasets.load_dataset("imagefolder", data_dir=str(root), split="train", cache_dir=str(cache / "datasets"))
        need(ds.info.builder_name == "imagefolder", "ACTUAL_NATIVE_IMAGEFOLDER_BUILDER")
        rows = native_rows(ds, datasets.Image, root, values)
    need(verify_input(root, pins, metadata) == values, "UNCHANGED_PINNED_IMAGEFOLDER_INPUT")
    return {"request": args.request, "step": args.parent + "." + os.environ["SLURM_STEP_ID"],
            "asset": ASSET, "source_family": FAMILY, "split": "train", "zero_device_scope": True,
            "planned_rows": 3, "native_imagefolder_rows": len(rows), "rows": rows,
            "native_provider": datasets.__version__, "providers": providers, "metadata_SHA256": digest(metadata),
            "catalogue_SHA256": RAT, "original_2766_SHA256": OLD, "excluded_holdout_plan_SHA256": PLAN,
            "optimizer_updates": 0, "passed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "verify-local", "native"))
    parser.add_argument("--catalogue", required=True, type=Path)
    parser.add_argument("--original-2766", required=True, type=Path)
    parser.add_argument("--holdout-plan", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache-parent", type=Path, default=Path("/tmp"))
    parser.add_argument("--provider-root", type=Path, default=Path("/training-runtime/site"))
    parser.add_argument("--request")
    parser.add_argument("--node", default="f13r4n03")
    parser.add_argument("--parent", default="1194900")
    args = parser.parse_args()
    for attr in ("catalogue", "original_2766", "holdout_plan", "input"):
        setattr(args, attr, Path(os.path.abspath(getattr(args, attr))))
    pins, metadata = contract(args)
    if args.mode == "native":
        value = native(args, pins, metadata)
    elif args.mode == "prepare":
        need(args.output is not None and not args.output.exists(), "NEW_PRIVATE_IMAGEFOLDER_OUTPUT")
        items = files(args.input, pins)
        args.output.mkdir(mode=0o700)
        for name, raw in {"metadata.jsonl": metadata, **{n: v[0] for n, v in items.items()}}.items():
            with (args.output / name).open("xb") as stream:
                stream.write(raw)
        need(verify_input(args.output.resolve(), pins, metadata) == items, "PRIVATE_IMAGEFOLDER_READBACK")
        value = {"prepared": True, "rows": 3, "native_imagefolder_rows": 0, "metadata_SHA256": digest(metadata)}
    else:
        items = verify_input(args.input, pins, metadata)
        value = {"verified": True, "rows": 3, "native_imagefolder_rows": 0, "metadata_SHA256": digest(metadata),
                 "RGB_SHA256": {n: v[1] for n, v in items.items()}}
    print(wire(value).decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
