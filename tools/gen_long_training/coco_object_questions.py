"""Turn official COCO instances into image-disjoint visual question tasks."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, islice
import json
from pathlib import Path
from zipfile import ZipFile

import dataset


PROMPTS = {
    "relation": "COCO object spatial relations",
    "count": "COCO visible object counting",
    "presence": "COCO object presence verification",
    "size": "COCO visible object size comparison",
}

EXTENDED_PROMPTS = {
    "compare_count": "COCO comparative object counting",
    "frame_position": "COCO absolute horizontal object localization",
}


def deterministic(text):
    return sha256(text.encode()).hexdigest()


def questions(boxes, categories, width, height, ident):
    positive = Counter(b["category_id"] for b in boxes if not b["iscrowd"])
    crowd = {b["category_id"] for b in boxes if b["iscrowd"]}
    order = sorted(positive, key=lambda c: deterministic(f"{ident}:{c}"))
    for cat in order[:3]:
        name, count = categories[cat], positive[cat]
        if cat not in crowd and count <= 5:
            yield "count", f'How many objects of category "{name}" are visible?', str(count)
        yield "presence", f'Is an object of category "{name}" visible? Reply yes or no.', "yes"
    absent = sorted(categories.keys() - positive.keys() - crowd, key=lambda c: deterministic(f"absent:{ident}:{c}"))
    for cat in absent[:min(len(order), 3)]:
        yield "presence", f'Is an object of category "{categories[cat]}" visible? Reply yes or no.', "no"
    clear = [b for b in boxes if (not b["iscrowd"] and b["category_id"] not in crowd
                                   and positive[b["category_id"]] == 1
                                   and b["bbox"][2] * b["bbox"][3] >= .004 * width * height)]
    for i, (first, second) in enumerate(combinations(sorted(clear, key=lambda b: b["id"]), 2)):
        if i == 3:
            break
        xa, ya, wa, ha = first["bbox"]
        xb, yb, wb, hb = second["bbox"]
        dx, dy = (xa + wa / 2 - xb - wb / 2) / width, (ya + ha / 2 - yb - hb / 2) / height
        a, b = categories[first["category_id"]], categories[second["category_id"]]
        if abs(dx) >= .16 and abs(dx) >= abs(dy) * 1.6:
            pair = ("left", "right") if dx < 0 else ("right", "left")
        elif abs(dy) >= .16 and abs(dy) >= abs(dx) * 1.6:
            pair = ("above", "below") if dy < 0 else ("below", "above")
        else:
            pair = None
        if pair:
            for left, right, answer in ((a, b, pair[0]), (b, a, pair[1])):
                yield "relation", f'Where is the center of the "{left}" relative to the "{right}"? Reply left, right, above, or below.', answer
        aa, ab = wa * ha, wb * hb
        if min(aa, ab) > 0 and max(aa, ab) >= 2.5 * min(aa, ab):
            options = (a, b) if int(deterministic(f"{ident}:{first['id']}:{second['id']}")[-1], 16) % 2 else (b, a)
            yield "size", f'Which object occupies the larger bounding box in the image, "{options[0]}" or "{options[1]}"?', a if aa > ab else b


def extended_questions(boxes, categories, width, height, ident):
    visible = defaultdict(list)
    crowd = {b["category_id"] for b in boxes if b["iscrowd"]}
    for box in boxes:
        if box["category_id"] not in crowd:
            visible[box["category_id"]].append(box["bbox"])

    stable = sorted(visible, key=lambda c: deterministic(f"compare:{ident}:{c}"))
    countable = [c for c in stable if len(visible[c]) <= 5 and all(
        w * h >= .004 * width * height for _, _, w, h in visible[c])]
    for first, second in islice(combinations(countable, 2), 2):
        for a, b in ((first, second), (second, first)):
            na, nb = len(visible[a]), len(visible[b])
            answer = "more" if na > nb else "fewer" if na < nb else "equal"
            yield "compare_count", (
                f'Are there more or fewer "{categories[a]}" objects than "{categories[b]}" objects in the image? '
                'Reply more, fewer, or equal.'), answer

    for cat in stable[:4]:
        if len(visible[cat]) != 1:
            continue
        x, _, w, h = visible[cat][0]
        center = (x + w / 2) / width
        if w * h < .004 * width * height or not 0 <= center <= 1:
            continue
        if min(abs(center - 1 / 3), abs(center - 2 / 3)) < .05:
            continue
        answer = "left" if center < 1 / 3 else "right" if center > 2 / 3 else "center"
        yield "frame_position", (
            f'Which horizontal third contains the center of the "{categories[cat]}"? '
            'Reply left, center, or right.'), answer


def build(source, annotation_zip, annotation_sha, release_sha, out, tasks=None):
    labels = PROMPTS | EXTENDED_PROMPTS
    tasks = tuple(PROMPTS) if tasks is None else tuple(tasks)
    if not tasks or len(set(tasks)) != len(tasks) or any(task not in labels for task in tasks):
        raise ValueError("Expected unique supported question tasks")
    if dataset.file_hash(annotation_zip) != annotation_sha or dataset.file_hash(source / "receipt.json") != release_sha:
        raise ValueError("Official asset or frozen photo release changed")
    raw = json.loads((source / "receipt.json").read_bytes())
    manifest = dataset.pinned(source, "manifest.jsonl", raw["outputs"]["manifest.jsonl"]["sha256"])
    photos = dataset.read_manifest(manifest)
    ids = {r["official_image_id"] for r in photos}
    if len(ids) != len(photos) or len({r["sha256"] for r in photos}) != len(photos):
        raise ValueError("Expected one independent entry per COCO image")
    assembled = {k: defaultdict(list) for k in tasks}
    with ZipFile(annotation_zip) as archive:
        boxes, images, categories = defaultdict(list), {}, {}
        for split in ("train", "val"):
            member = json.loads(archive.read(f"annotations/instances_{split}2017.json"))
            table = {v["id"]: v["name"] for v in member["categories"]}
            if categories and categories != table:
                raise ValueError("COCO category metadata differs across splits")
            categories = table
            images.update((r["id"], (r["width"], r["height"])) for r in member["images"] if r["id"] in ids)
            for row in member["annotations"]:
                if row["image_id"] in ids:
                    boxes[row["image_id"]].append(row)
    for photo in photos:
        ident = photo["official_image_id"]
        split = photo["split"]
        if split not in dataset.SPLITS or photo["license"] != "CC-BY-2.0" or not photo["attribution"]["photo_page"]:
            raise ValueError("Incomplete photo provenance")
        path = dataset.pinned(source, photo["file"], photo["sha256"])
        generators = [questions]
        if any(task in EXTENDED_PROMPTS for task in tasks):
            generators.append(extended_questions)
        index = 0
        for generator in generators:
            for kind, q, answer in generator(boxes[ident], categories, *images[ident], ident):
                if kind in assembled:
                    assembled[kind][split].append((ident, index, path, q, answer))
                index += 1
    results = {}
    for kind, items in assembled.items():
        rows = {s: len(items[s]) for s in dataset.SPLITS}
        groups = {s: len({r[0] for r in items[s]}) for s in dataset.SPLITS}
        if min(groups.values()) < 32:
            results[kind] = dict(state="INSUFFICIENT_COVERAGE", rows=rows, groups=groups)
            continue
        run = out / kind
        dst = run / "dataset"
        dst.mkdir(parents=True, exist_ok=False)
        paths = {s: dst / f"{s}.jsonl" for s in dataset.SPLITS}
        blind = []
        for split, path in paths.items():
            records = []
            for ident, i, image, question, answer in items[split]:
                row = dict(images=[str(image)], messages=[dict(role="user", content="<image>\n" + question)])
                if split == "test":
                    index = f"{ident}:{i}"
                    row["id"] = index
                    blind.append(dict(id=index, group=ident, answer=answer))
                else:
                    row["messages"].append(dict(role="assistant", content=answer))
                records.append(row)
            dataset.write_rows(path, records)
        gold = dst / "blind-labels.jsonl"
        dataset.write_rows(gold, blind)
        receipt = dict(schema=1, model="minicpm", dataset_name=labels[kind], rows=rows, groups=groups,
                       manifest_sha256=dataset.file_hash(manifest), source_release_receipt_sha256=release_sha,
                       annotation_sha256=annotation_sha, blind_gold_sha256=dataset.file_hash(gold),
                       outputs={s: p.relative_to(run).as_posix() for s,p in paths.items()},
                       output_sha256={s: dataset.file_hash(p) for s,p in paths.items()})
        if kind in EXTENDED_PROMPTS:
            receipt["answer_counts"] = {s: dict(Counter(item[4] for item in items[s])) for s in dataset.SPLITS}
        dataset.write(dst / "receipt.json", receipt)
        results[kind] = dict(state="INPUT_READY", run=str(run), receipt_sha256=dataset.file_hash(dst / "receipt.json"),
                             receipt=receipt)
    return results


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("annotations", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--annotations-sha256", required=True)
    p.add_argument("--release-sha256", required=True)
    p.add_argument("--tasks", nargs="+", choices=tuple(PROMPTS | EXTENDED_PROMPTS))
    a = p.parse_args()
    print(json.dumps(build(a.source.resolve(strict=True), a.annotations.resolve(strict=True), a.annotations_sha256,
                           a.release_sha256, a.output.resolve(), a.tasks), ensure_ascii=False))


if __name__ == "__main__":
    main()
