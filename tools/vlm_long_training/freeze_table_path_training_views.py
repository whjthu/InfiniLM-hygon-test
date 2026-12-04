"""Freeze matched native InternVL table-path arms and a separate evaluation view."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


SPLITS = ("train", "dev", "test")
ARMS = ("candidate", "control")


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return digest(path)


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    return digest(path)


def read_release(folder, expected):
    path = folder / "receipt.json"
    receipt = read_json(path)
    if receipt["counts"] != expected or receipt["missing_independent_splits"] is not False:
        raise ValueError("Original generator did not produce the frozen rows and layout groups")
    for name in ("train.jsonl", "dev.jsonl", "test.jsonl", "media.json", "gold.private.jsonl"):
        if digest(folder / name) != receipt["outputs"][name]["sha256"]:
            raise ValueError(f"Source manifest changed: {name}")
    return receipt, digest(path)


def rows_for_split(folder, split):
    rows = read_rows(folder / f"{split}.jsonl")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate stable row IDs in {split}")
    for row in rows:
        roles = [value["role"] for value in row["messages"]]
        expected = ["user"] if split == "test" else ["user", "assistant"]
        if roles != expected or len(row["images"]) != 1:
            raise ValueError(f"Interrupted train/blind role separation in {split}")
    return rows


def media_leaf(mapping, row, folder, split):
    pinned = row["images"][0]
    path = Path(pinned).resolve(strict=True)
    if path.parent != folder / "images" or not path.name.endswith(".png") or mapping[pinned]["split"] != split:
        raise ValueError("Pinned image escapes the generator's split or source directory")
    return path, mapping[pinned]["sha256"]


def materialize(project, candidate, control, output, groups, repeats, lineage_sha):
    project = project.resolve(strict=True)
    candidate, control = candidate.resolve(strict=True), control.resolve(strict=True)
    output = output.resolve()
    if output.exists() or not all(path.is_relative_to(project) for path in (candidate, control, output)):
        raise ValueError("Freeze to a new release under the shared project")
    if len(groups) != 3 or min(*groups, repeats) < 1:
        raise ValueError("Need positive disjoint split groups and examples per group")
    expected = {split: {"rows": count * repeats * 2, "groups": count}
                for split, count in zip(SPLITS, groups, strict=True)}
    directories = {"candidate": candidate, "control": control}
    receipts, source_hashes = {}, {}
    for arm, path in directories.items():
        receipts[arm], source_hashes[arm] = read_release(path, expected)
        if receipts[arm]["source_sha256"] != lineage_sha:
            raise ValueError("Renderer used the wrong source lineage")
    mappings = {arm: read_json(path / "media.json") for arm, path in directories.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    all_ids, image_splits = set(), {}
    with TemporaryDirectory(dir=output.parent, prefix=".table-path-freeze-") as temp:
        stage = Path(temp) / output.name
        for path in ("candidate/data", "control/data", "training-media/train", "training-media/dev",
                     "evaluation/public/images", "evaluation/private"):
            (stage / path).mkdir(parents=True, mode=0o700)
        manifests = {arm: {} for arm in ARMS}
        media = {}
        for split in SPLITS:
            left, right = [rows_for_split(directories[arm], split) for arm in ARMS]
            if len(left) != expected[split]["rows"] or len(right) != len(left):
                raise ValueError(f"Unexpected paired comparison row count in {split}")
            split_media, seen_ids = {}, set()
            for one, two in zip(left, right, strict=True):
                if one["id"] != two["id"] or one["id"] in all_ids:
                    raise ValueError("Arms have different row order or data cross a split")
                all_ids.add(one["id"])
                seen_ids.add(one["id"])
                a, a_sha = media_leaf(mappings["candidate"], one, candidate, split)
                b, b_sha = media_leaf(mappings["control"], two, control, split)
                if a.name != b.name or a_sha != b_sha:
                    raise ValueError("Arms have different original image identities")
                if split != "train" and one["messages"] != two["messages"]:
                    raise ValueError("Arms changed the evaluation questions or targets")
                relative = (Path("evaluation/public/images") if split == "test"
                            else Path("training-media") / split) / a.name
                rewritten = str(output / relative)
                one["images"] = two["images"] = [rewritten]
                if rewritten not in split_media:
                    if digest(a) != a_sha or digest(b) != b_sha or image_splits.setdefault(a_sha, split) != split:
                        raise ValueError("Actual rendered image changed or is shared across a split")
                    os.link(a, stage / relative)
                    split_media[rewritten] = {"sha256": a_sha, "split": split}
            if len(split_media) != expected[split]["rows"] // 2:
                raise ValueError("Expected exactly one rendered image per swapped pair")
            if split == "test":
                gold = read_rows(candidate / "gold.private.jsonl")
                if ({row["id"] for row in gold} != seen_ids or len(gold) != len(left)
                        or gold != read_rows(control / "gold.private.jsonl")):
                    raise ValueError("Private gold differs between arms or leaks into a prompt")
                test_sha = write_rows(stage / "evaluation/public/test.jsonl", left)
                test_media = write_json(stage / "evaluation/public/media.json", split_media)
                answer_path = stage / "evaluation/private/gold.jsonl"
                gold_sha = write_rows(answer_path, gold)
                answer_path.chmod(0o600)
            else:
                media.update(split_media)
                for arm, rows in zip(ARMS, (left, right), strict=True):
                    manifests[arm][split] = write_rows(stage / arm / "data" / f"{split}.jsonl", rows)

        training_hashes = {}
        training_rows = {split: expected[split]["rows"] for split in ("train", "dev")}
        training_images = {split: count // 2 for split, count in training_rows.items()}
        for arm in ARMS:
            data = stage / arm / "data"
            media_sha = write_json(data / "media.json", media)
            training_hashes[arm] = write_json(data / "data.json", {
                "model_key": "internvl", "source": "internvl-merged-table-header-path",
                "version": f"v1-{arm}", "rows": training_rows, "images": training_images,
                "jsonl_sha256": manifests[arm], "media_sha256": media_sha,
            })
        if manifests["candidate"]["train"] == manifests["control"]["train"] or (
                manifests["candidate"]["dev"] != manifests["control"]["dev"]):
            raise ValueError("Expected distinct training objectives and one common development set")
        report = {
            "schema": 1, "lineage_sha256": lineage_sha, "render_receipt_sha256": source_hashes,
            "counts": expected, "training_manifest_sha256": training_hashes,
            "shared_training_image_count": len(media), "train_test_id_overlap": 0,
            "cross_split_image_sha_overlap": 0, "evaluation_prompts_sha256": test_sha,
            "evaluation_media_sha256": test_media, "private_gold_sha256": gold_sha,
            "formal_training_authorized": False,
        }
        write_json(stage / "receipt.json", report)
        stage.rename(output)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "candidate", "control", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--groups", type=int, nargs=3, default=(1500, 100, 100))
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--lineage-sha", required=True)
    args = parser.parse_args()
    report = materialize(args.project, args.candidate, args.control, args.output,
                         args.groups, args.repeats, args.lineage_sha)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
