"""Freeze the answerless CLEVR development pairs used to compare output instructions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import stat


RECEIPT = "792698f8beb99faf4d952d323e1227dc1d3c9d07d70dae64da4122d14ec61d3b"
HISTORICAL = "1808e416bd6817087fbb6bea68de69d0c578affb2c5b1a6f19d93587a952878b"
COUNTS = {"train": 64, "dev": 16, "calibration": 16, "original_val16": 16}
PROMPTS = {
    "original": "<image>List the visible objects by color and shape with their counts. Only include objects that are present.",
    "compact": ("<image>List the visible objects by color and shape with their counts. Only include objects that are present. "
                "Write one line with one group per color and shape. Format each group as count color shape with a numeric "
                "count. Separate groups with semicolons. Output only the list."),
}


def digest(raw):
    return sha256(raw).hexdigest()


def wire(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")) + "\n").encode()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(root, relative, limit, pin=None):
    root = root.resolve(strict=True)
    path = root / relative
    require(path.resolve(strict=True) == path and path.is_relative_to(root)
            and stat.S_ISREG(path.lstat().st_mode), "input path escapes the frozen source")
    with path.open("rb") as f:
        raw = f.read(limit + 1)
    require(0 < len(raw) <= limit and (pin is None or digest(raw) == pin), "input extent or SHA differs")
    return raw


def inventory(corpus, historical):
    receipt = json.loads(read(corpus, "RECEIPT.json", 64 << 10, RECEIPT))
    groups = {}
    for group in ("train", "dev", "calibration"):
        name = group + ".jsonl"
        source = [json.loads(line) for line in read(corpus, name, 128 << 10, receipt["sha256"][name]).splitlines()]
        if group != "train":
            require(all(set(row) == {"images", "messages"} and [m["role"] for m in row["messages"]] == ["user"]
                        for row in source), "prospective input contains extra roles or fields")
        groups[group] = [(row["images"][0], read(corpus, row["images"][0], 2 << 20)) for row in source]
    original = json.loads(read(historical, "IMAGES.json", 16 << 10, HISTORICAL))
    groups["original_val16"] = [("images/" + Path(p["name"]).name,
                                 read(historical, "images/" + Path(p["name"]).name, 2 << 20, p["SHA256"]))
                                for p in original]
    content = {}
    for group, members in groups.items():
        pins = {digest(raw) for _, raw in members}
        require(len(pins) == len(members) == COUNTS[group], "missing or duplicate inputs in a split")
        content[group] = pins
    require(len(set.union(*content.values())) == sum(COUNTS.values()), "cross-split duplicate image")
    return groups["dev"], {k: digest(("\n".join(sorted(v)) + "\n").encode()) for k,v in content.items()}


def put(path, data):
    with path.open("xb") as stream:
        stream.write(data)


def build(corpus, historical):
    images, roster = inventory(corpus, historical)
    files = {}
    requests = []
    image_manifest = []
    for pair, (_, raw) in enumerate(images):
        path = f"images/{pair:02d}.png"
        files[path] = raw
        image_manifest.append(dict(pair=pair, file=path, bytes=len(raw), SHA256=digest(raw)))
        order = tuple(PROMPTS) if pair % 2 == 0 else tuple(reversed(PROMPTS))
        for variant in order:
            requests.append(dict(pair=pair, variant=variant, images=[path],
                                 messages=[dict(role="user", content=PROMPTS[variant])]))
    files["requests.jsonl"] = b"".join(map(wire, requests))
    files["IMAGES.json"] = wire(image_manifest)
    report = dict(schema="llava.clevr.format_development.v1", image_split="dev", image_count=len(images),
                  answerless_requests=len(requests), planned_generations=len(requests) * 2,
                  ordered_weight_arms=["base", "cp25"], prompt_variants=list(PROMPTS),
                  greedy=True, max_new_tokens=128, source_receipt_SHA256=RECEIPT,
                  historical_16_image_manifest_SHA256=HISTORICAL, distinct_image_count=sum(COUNTS.values()),
                  comparison_roster_SHA256=roster, heldout_labels_opened=0, model_calls=0)
    report["requests_SHA256"] = digest(files["requests.jsonl"])
    report["images_SHA256"] = digest(files["IMAGES.json"])
    return files, report


def prepare(corpus, historical, output):
    files, report = build(corpus, historical)
    output.mkdir(mode=0o700)
    (output / "images").mkdir(mode=0o700)
    for name, data in files.items():
        put(output / name, data)
    for name, data in files.items():
        read(output, name, len(data), digest(data))
    put(output / "SCOPE.json", wire(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "historical", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.corpus, args.historical, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
