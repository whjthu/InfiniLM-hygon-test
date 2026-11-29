"""Verify, stage and bind seven SDXL training-only ImageFolder rows."""

from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import stat


ARCHIVES = (
    "c1a5ed37c352ccf03f5a4ee9b4a3073e6b70dc8a63cdde1b960322b28efab472",
    "a9ee050569e6be87a9fef64a54e8b03f0ffb7367b5cf4fb4c40686c6fc394560",
)
IMAGE_ID = "sha256:9906c8cc26fefb917b5067a792f976b8e672118e4ee1f52f5826ec7fe72a567e"
ORIGINAL_REQUESTS = {"abd5c98bc5dc", "a9a91b5727d8", "a0b179fcd546", "5a239b8df9b0"}
NAMES = (
    "metal_tool_chest_original.png", "metal_tool_chest_side.png",
    "painted_wooden_stool_original.png", "painted_wooden_stool_side.png",
    "view-00-rgb.png", "view-01-rgb.png", "view-02-rgb.png",
)
METADATA = "metadata.jsonl"
COUNT = len(NAMES)
HOLDOUT_FAMILIES = {"cassette_player", "vintage_electric_kettle", "vintage_telephone_wall_clock"}
TRAIN_FAMILIES = {"metal_tool_chest", "painted_wooden_stool", "wrenches"}
HEX = re.compile(r"[a-f0-9]{64}")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def document(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(raw):
    return sha256(raw).hexdigest()


def pin(raw):
    return {"bytes": len(raw), "SHA256": digest(raw)}


def read(path, cap):
    require(path.is_absolute() and path.resolve(strict=True) == path and stat.S_ISREG(path.lstat().st_mode),
            "Expected canonical regular input")
    with path.open("rb") as stream:
        raw = stream.read(cap + 1)
    require(0 < len(raw) <= cap, "Unexpected input byte extent")
    return raw


def archived_rows(four_raw, ratchet_raw):
    require((digest(four_raw), digest(ratchet_raw)) == ARCHIVES, "Wrong training-only source reports")
    four = json.loads(four_raw)
    ratchet = json.loads(ratchet_raw)["independent"]["response"]["original_guest"]
    require(set(four["render"]["train_families"]) | {ratchet["source_family"]} == TRAIN_FAMILIES
            and set(four["render"]["holdout_excluded"]) == HOLDOUT_FAMILIES
            and TRAIN_FAMILIES.isdisjoint(HOLDOUT_FAMILIES) and ratchet["split"] == "train"
            and ratchet["original_2766_SHA256"] == ARCHIVES[0]
            and ratchet["passed"] and ratchet["native_imagefolder_rows"] == 3,
            "Unexpected source family or split")
    rows = [
        {"name": item["filename"], "file_SHA256": item["original_file_SHA256"],
         "caption_SHA256": item["caption_SHA256"], "decoded_RGB_SHA256": item["decoded_RGB_SHA256"]}
        for item in four["target"]["rows"]
    ]
    rows.extend({k: item[k] for k in ("name", "file_SHA256", "caption_SHA256", "decoded_RGB_SHA256")}
                for item in ratchet["rows"])
    require(tuple(row["name"] for row in rows) == NAMES, "Wrong canonical ImageFolder order")
    return rows, (four["render"]["files"][METADATA]["SHA256"], ratchet["metadata_SHA256"])


def members(root, rows, metadata_sha=None, *, decode=False):
    names = tuple(row["name"] for row in rows)
    require(root.resolve(strict=True) == root and {p.name for p in root.iterdir()} == {*names, METADATA},
            "Unexpected ImageFolder members")
    source = {name: read(root / name, 1 << 20) for name in (*names, METADATA)}
    meta = source[METADATA]
    require(metadata_sha is None or digest(meta) == metadata_sha, "Frozen metadata differs")
    items = [json.loads(line) for line in meta.splitlines()]
    require(tuple(item["file_name"] for item in items) == names, "Missing, duplicated or reordered row")
    records = []
    for index, (row, item) in enumerate(zip(rows, items, strict=True)):
        name, text = row["name"], item["text"]
        require(set(item) == {"file_name", "text"} and isinstance(text, str) and bool(text.strip())
                and digest(text.encode()) == row["caption_SHA256"] and
                digest(source[name]) == row["file_SHA256"], "Image or caption pin differs")
        if decode:
            from PIL import Image

            with Image.open(BytesIO(source[name])) as image:
                require((image.format, image.mode, image.size) == ("PNG", "RGB", (256, 256))
                        and digest(image.tobytes()) == row["decoded_RGB_SHA256"], "Decoded RGB pin differs")
        records.append(dict(id=index, path=name, sha256=row["file_SHA256"], caption_sha256=digest(document(text))))
    return source, items, records


def tree(source, records):
    inventory = [dict(path=name, bytes=len(raw), sha256=digest(raw)) for name, raw in sorted(source.items())]
    return dict(records=records, ordered_sha256=digest(document(records)), tree_sha256=digest(document(inventory)))


def stage(four, ratchet, four_raw, ratchet_raw, target):
    rows, metadata_shas = archived_rows(four_raw, ratchet_raw)
    a, a_items, a_records = members(four, rows[:4], metadata_shas[0])
    b, b_items, b_records = members(ratchet, rows[4:], metadata_shas[1])
    source = {**a, **b}
    source[METADATA] = b"".join(document(item) + b"\n" for item in a_items + b_items)
    data = tree(source, a_records + [dict(record, id=offset) for offset, record in enumerate(b_records, 4)])
    receipt = dict(archives=list(ARCHIVES), rows=rows, files={name: pin(raw) for name, raw in source.items()},
                   data=data, train_families=sorted(TRAIN_FAMILIES), holdout_families=sorted(HOLDOUT_FAMILIES))
    target.mkdir(mode=0o700)
    folder = target / "imagefolder"
    folder.mkdir(mode=0o700)
    for name, raw in source.items():
        with (folder / name).open("xb") as stream:
            stream.write(raw)
    proof = target / "input.json"
    raw = document(receipt) + b"\n"
    # Read back every member against both frozen source projections before sealing.
    readback, _, records = members(folder, rows, receipt["files"][METADATA]["SHA256"])
    require(tree(readback, records) == data, "Staged tree differs from source")
    with proof.open("xb") as stream:
        stream.write(raw)
    return dict(receipt, receipt_file=pin(raw))


def bind_data(root, proof, proof_sha, *, decode=False):
    raw = read(proof, 64 << 10)
    require(digest(raw) == proof_sha, "Wrong staged input receipt")
    spec = json.loads(raw)
    require(spec["archives"] == list(ARCHIVES) and tuple(row["name"] for row in spec["rows"]) == NAMES
            and set(spec["files"]) == {*NAMES, METADATA} and spec["train_families"] == sorted(TRAIN_FAMILIES)
            and spec["holdout_families"] == sorted(HOLDOUT_FAMILIES), "Unexpected staged input contract")
    source, _, records = members(root, spec["rows"], spec["files"][METADATA]["SHA256"], decode=decode)
    data = tree(source, records)
    require({name: pin(raw) for name, raw in source.items()} == spec["files"] and data == spec["data"],
            "Staged input bytes differ")
    return data


def check_updates(raw, start, stop, records):
    require(len(raw) <= 2 << 20 and len(records) == COUNT, "Expected bounded seven-row ledger")
    rows = [json.loads(line) for line in raw.splitlines()]
    require([row["global_step"] for row in rows] == list(range(start, stop + 1)), "Missing optimizer updates")
    epochs = {}
    for row in rows:
        step, sample = row["global_step"], row["sample_witness"]
        epoch, batch = divmod(step - 1, COUNT)
        ids, tensors = sample["sample_ids"], sample["tensors"]
        require(type(step) is int and math.isfinite(row["loss"]) and math.isfinite(row["grad_norm"])
                and row["grad_norm"] > 0 and (sample["epoch"], sample["batch_index"]) == (epoch, batch)
                and len(ids) == 1 and type(ids[0]) is int and 0 <= ids[0] < COUNT
                and sample["samples"] == [records[ids[0]]], "Invalid native sample or loss")
        require(set(tensors) == {"pixel_values", "input_ids_one", "input_ids_two"}
                and all(isinstance(value, str) and HEX.fullmatch(value) for value in tensors.values()),
                "Missing native operand identities")
        used = epochs.setdefault(epoch, set())
        require(ids[0] not in used, "Repeated row within one epoch")
        used.add(ids[0])
    for epoch, used in epochs.items():
        if start <= epoch * COUNT + 1 and (epoch + 1) * COUNT <= stop:
            require(used == set(range(COUNT)), "Incomplete full seven-row epoch")
    return rows


def cp20_projection(helper, path, doc):
    payload = helper.restricted_load(path / helper.STATE, numpy_rng=True)
    state = payload["state"]
    cursor = state["data"]
    helper.validate_cursor(cursor, COUNT)
    epoch, index = divmod(20 - 1, COUNT)
    require(set(payload) == {"contract", "step", "state"} and type(payload["step"]) is int and payload["step"] == 20
            and payload["contract"] == doc["contract"] and helper.state_sha(state) == doc["state_sha256"]
            and helper.preflight(path) == doc and (cursor["epoch"], cursor["consumed"]) == (epoch, index + 1)
            and sorted(cursor["order"]) == list(range(COUNT)), "Wrong CP20 state or cursor")
    return dict(step=20, epoch=epoch, consumed=index + 1, order=list(cursor["order"]),
                state_sha256=doc["state_sha256"], checkpoint_manifest_SHA256=helper.file_sha(path / helper.MANIFEST))
