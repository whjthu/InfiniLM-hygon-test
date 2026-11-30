ROW_SCHEMA_REQUEST = "03bc993b939141adbe4a93e96ecd9e55"
ROW_SCHEMA_SHA256 = "8f069d79463c1ffa5281c434883b71982033f1418a477d2e29e41976a20f1664"
FAILED_STEP = "1103606.6039"
FAILED_REQUESTS = ("1b9b9c95757342b486f674165aaad90d", "ca5089ab5c304b32b1b04c1ed580e989")
EXPECTED_SOURCES = __FROZEN_SOURCE_DIGESTS__
FIVE_ROOT = PROJECT / "results/training-gemma-vizwiz-five-native-input-audit-v1/data/images"
SEVEN_ROOT = PROJECT / "results/training-gemma-vizwiz-reviewed-train-native-v1/data/images"


def raw_projection(row, position):
    """Validate original VizWiz metadata before producing the Arrow comparison fields."""
    need(type(row) is dict and set(row) == {"group", "id", "images", "messages", "source", "split"} and
         all(type(row[key]) is str for key in ("group", "id", "source", "split")) and
         type(row["images"]) is type(row["messages"]) is list,
         "EXACT_ORIGINAL_VIZWIZ_SIX_TYPED_FIELDS")
    need(row["source"] == "VizWiz-VQA" and row["split"] == "train" and
         0 < len(row["id"]) <= 256 and row["id"].strip() == row["id"],
         "EXACT_ORIGINAL_VIZWIZ_TRAIN_PROVENANCE")
    need(len(row["images"]) == 1 and type(row["images"][0]) is str and
         len(row["messages"]) == 2 and all(type(message) is dict for message in row["messages"]),
         "EXACT_ORIGINAL_VIZWIZ_MESSAGE_AND_IMAGE_TYPES")
    from pathlib import PurePosixPath
    image = PurePosixPath(row["images"][0])
    expected_parent = FIVE_ROOT if position % 12 < 5 else SEVEN_ROOT
    need(image.as_posix() == row["images"][0] and image.parent == PurePosixPath(expected_parent.as_posix()) and
         re.fullmatch(r"VizWiz_train_[0-9]{8}\.jpg", image.name) and
         row["group"] == lineage.digest(image.name.encode("utf-8")),
         "EXACT_ORIGINAL_VIZWIZ_IMAGE_GROUP_AND_SOURCE_STAGE")
    canonical = lineage.canonical_row({"messages": row["messages"], "images": row["images"]})
    need(canonical["messages"][0]["content"].startswith("<image>\n"), "EXACT_ORIGINAL_VIZWIZ_MEDIA_MARKER")
    return canonical


def view_rows(raw, wanted=VIEW_SHA, size=VIEW_BYTES, first12=EXPECTED_SOURCES):
    need(len(raw) == size and lineage.digest(raw) == wanted, "EXACT_ORIGINAL_800_VIEW_BYTES")
    rows = raw.splitlines(keepends=True)
    need(len(rows) == N and all(row.endswith(b"\n") for row in rows), "EXACT_800_COMPLETE_SOURCE_LINES")
    hashes = [lineage.digest(row) for row in rows]
    need(tuple(hashes[:12]) == first12 and len(set(hashes[:12])) == 12 and
         hashes == [hashes[i % 12] for i in range(N)] and Counter(Counter(hashes).values()) == {66: 4, 67: 8},
         "EXACT_FROZEN_TWELVE_SOURCE_ROSTER")
    parsed = [lineage.strict_json(row) for row in rows]
    values = {i: (raw_projection(row, i), None) for i, row in enumerate(parsed)}
    need(len({row["id"] for row in parsed[:12]}) == len({row["group"] for row in parsed[:12]}) == 12,
         "EXACT_TWELVE_DISTINCT_ORIGINAL_SOURCE_IDENTITIES")
    return values, hashes
