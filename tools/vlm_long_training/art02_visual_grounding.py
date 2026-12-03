"""Prepare and score original ART02 image pairs for Qwen visual grounding."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import json
import re


SOURCE_RECEIPT = "40af9b3d30bf286bbc25e4d77840c953e6a94ebabae2d824b1e69f502a4d565b"
SOURCE_MANIFEST = "d351643e9417b73745e0ba419f675deca4480de164b29ac88f80117f581ebc6e"
SPLITS = {"train": (6400, 320), "dev": (512, 32), "test": (512, 32)}
COLORS = frozenset(("blue", "green", "orange", "red"))
FLIP = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}
CONTRACT = "art02-visual-grounding-supervised/v1"


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def pinned(path, expected):
    if not re.fullmatch(r"[a-f0-9]{64}", expected) or digest(path) != expected:
        raise ValueError(f"Bytes differ from the named input pin: {path.name}")
    return path


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def json_text(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def write(path, records):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json_text(record) + "\n")


def output_path(path):
    if path.exists() or path.is_symlink():
        raise ValueError(f"Output must be new: {path}")
    return path.parent.resolve(strict=True) / path.name


def disjoint(*paths):
    for n, path in enumerate(paths):
        if any(path.is_relative_to(other) or other.is_relative_to(path) for other in paths[:n]):
            raise ValueError("Source, blind key and generated outputs must use disjoint roots")


def release(public):
    receipt = json.loads(pinned(public / "receipt.json", SOURCE_RECEIPT).read_bytes())
    manifest = pinned(public / "manifest.jsonl", SOURCE_MANIFEST)
    sizes = {name: (entry["rows"], entry["groups"]) for name, entry in receipt["splits"].items()}
    if (receipt["manifest_sha256"] != SOURCE_MANIFEST or sizes != SPLITS
            or receipt["license"] != "project-original-internal-research"
            or (receipt["width"], receipt["height"]) != (512, 512)):
        raise ValueError("Unexpected project-original ART02 release")
    return receipt, manifest


def read_split(manifest, private, receipt, split):
    by_id = {}
    seen_sha = set()
    suffix = f'"split": "{split}"}}'.encode()
    with manifest.open("rb") as stream:
        for line in stream:
            # The source writer puts split last. Decide membership before loading the caption.
            if not line.rstrip().endswith(suffix):
                continue
            row = json.loads(line)
            ident = row["id"]
            if (row["split"] != split or not re.fullmatch(r"[a-f0-9]{24}", ident) or ident in by_id
                    or not re.fullmatch(rf"art02-{split}-family-[0-9]{{4}}", row["group"])
                    or row["file"] != f"media/{ident}.png" or row["sha256"] in seen_sha
                    or row["license"] != receipt["license"] or row["source"] != "project-original-rendered-art02"):
                raise ValueError("Invalid ART02 image identity, placement or rights")
            seen_sha.add(row["sha256"])
            by_id[ident] = row
    pin = receipt["splits"][split]["gold_sha256"]
    annotations = pinned(private / f"{split}.gold.jsonl", pin)
    seen = set()
    for answer in rows(annotations):
        ident = answer["id"]
        image = by_id[ident]
        if (ident in seen or answer["group"] != image["group"] or answer["split"] != split
                or set(answer) != {"id", "group", "split", "objects"}):
            raise ValueError("Image/annotation join disagrees with the frozen split")
        seen.add(ident)
        yield image, answer["objects"]
    if (len(seen), len({by_id[i]["group"] for i in seen})) != SPLITS[split] or set(by_id) != seen:
        raise ValueError("Frozen image, annotation or layout coverage is incomplete")


def labels(ident, objects):
    by_color = defaultdict(list)
    for obj in objects:
        color, pos = obj["color"], obj["position"]
        if color not in COLORS or pos not in FLIP:
            raise ValueError("Unknown color or position in source annotation")
        x, y = obj["x"], obj["y"]
        if not (0 <= x < 512 and 0 <= y < 512):
            raise ValueError("Source glyph outside image")
        p = {"left": x < 256, "right": x > 256, "top": y < 256, "bottom": y > 256}
        if not p[pos]:
            raise ValueError("Source glyph crosses its annotated half")
        by_color[color].append(pos)
    if len(by_color) != 2 or not 2 <= len(objects) <= 5:
        raise ValueError("Expected two populated ART02 colors")
    first, second = sorted(by_color)
    a, b = by_color[first], by_color[second]
    if len(set(a)) != 1 or len(set(b)) != 1 or a[0] != FLIP[b[0]]:
        raise ValueError("Cannot reflect a layout without opposite clusters")
    color = [first, second][sha256(ident.encode()).digest()[0] % 2]
    side = by_color[color][0]
    count = len(by_color[color])
    return color, side, count


def question(color):
    return (f"Locate and count the {color} shapes. Return a JSON object with the keys "
            '"position" and "count". Use left, right, top or bottom for position, '
            "and the integer number of shapes for count.")


def pairs(public, split_rows, stage, final):
    from PIL import Image

    media_root = (public / "media").resolve(strict=True)
    if not media_root.is_relative_to(public.resolve(strict=True)):
        raise ValueError("Release media must live within the original project release")
    used = set()
    for asset, objects in split_rows:
        ident = asset["id"]
        color, side, count = labels(ident, objects)
        source = (public / asset["file"]).resolve(strict=True)
        if not source.is_relative_to(media_root):
            raise ValueError("Original image path leaves release media")
        with Image.open(pinned(source, asset["sha256"])) as raw:
            if raw.size != (512, 512) or raw.format != "PNG":
                raise ValueError("Original ART02 image format changed")
            image = raw.convert("RGB")
        reflection = (Image.Transpose.FLIP_LEFT_RIGHT if side in {"left", "right"}
                      else Image.Transpose.FLIP_TOP_BOTTOM)
        relative = []
        for view, view_side, raster in (("original", side, image), ("mirror", FLIP[side], image.transpose(reflection))):
            key = sha256(f"{ident}:{view}".encode()).hexdigest()[:16]
            if key in used:
                raise ValueError("Derived media ID collision")
            used.add(key)
            name = f"{key}.jpg"
            media = stage / name
            raster.save(media, format="JPEG", quality=95, subsampling=0, optimize=False, progressive=False)
            prompt = {"id": key, "prompt": question(color), "image": str(final / name), "sha256": digest(media)}
            gold = {"id": key, "pair": ident, "group": asset["group"], "view": view,
                    "color": color, "position": view_side, "count": count}
            relative.append(prompt["sha256"])
            yield prompt, gold
        if relative[0] == relative[1]:
            raise ValueError("Original and reflected media must differ")


def answer_fields(record):
    return {"position": record["position"], "count": record["count"]}


def swift_row(prompt, label):
    return {"images": [prompt["image"]], "messages": [
        {"role": "user", "content": "<image>" + prompt["prompt"]},
        {"role": "assistant", "content": json_text(answer_fields(label))},
    ]}


def prepare(public, private, output):
    receipt, manifest = release(public)
    disjoint(public, private, output)
    with TemporaryDirectory(dir=output.parent, prefix=".art02-grounding-train-") as work:
        stage = Path(work)
        bundle = stage / "bundle"
        media = bundle / "data/images"
        media.mkdir(parents=True)
        prior = defaultdict(Counter)
        image_pins, dev_prompts = [], []
        for split in ("train", "dev"):
            def examples():
                sources = read_split(manifest, private, receipt, split)
                for prompt, gold in pairs(public, sources, media, output / "data/images"):
                    image_pins.append({"file": Path(prompt["image"]).name, "sha256": prompt["sha256"]})
                    if split == "train":
                        prior[gold["color"]][(gold["position"], gold["count"])] += 1
                    else:
                        dev_prompts.append(prompt)
                    yield swift_row(prompt, gold)
            write(bundle / f"data/{split}.jsonl", examples())
        write(bundle / "data/media-sha256.jsonl", image_pins)
        write(bundle / "dev-prompts.jsonl", dev_prompts)
        text_prior = {}
        for color in sorted(COLORS):
            position, count = min(prior[color], key=lambda key: (-prior[color][key], key))
            text_prior[color] = {"position": position, "count": count}
        write(bundle / "text-only-prior.json", [text_prior])
        data = {
            "contract": CONTRACT, "source_receipt_sha256": SOURCE_RECEIPT, "source_manifest_sha256": SOURCE_MANIFEST,
            "rows": {name: SPLITS[name][0] * 2 for name in ("train", "dev")},
            "groups": {name: SPLITS[name][1] for name in ("train", "dev")},
            "jsonl_sha256": {name: digest(bundle / f"data/{name}.jsonl") for name in ("train", "dev")},
            "media_sha256": digest(bundle / "data/media-sha256.jsonl"),
            "dev_prompts_sha256": digest(bundle / "dev-prompts.jsonl"),
            "text_only_prior_sha256": digest(bundle / "text-only-prior.json"), "training_test_labels_opened": False,
        }
        write(bundle / "data/data.json", [data])
        write(bundle / "dataset-contract.json", [{
            "data_manifest_sha256": digest(bundle / "data/data.json"), "data_manifest_contract": CONTRACT,
            "display": {"name": "ART02", "version": "geometry-grounding-mirror-v1",
                        "title": "Qwen3-VL 彩色图形方位与计数", "method": "原图与镜像配对监督微调"},
        }])
        bundle.rename(output)


def prepare_blind(public, private, prompts, key):
    receipt, manifest = release(public)
    disjoint(public, private, prompts, key)
    with TemporaryDirectory(dir=prompts.parent, prefix=".art02-grounding-blind-") as tmp:
        bundle = Path(tmp) / "bundle"
        media = bundle / "images"
        media.mkdir(parents=True)
        gold_rows = []
        def prompt_rows():
            for prompt, gold in pairs(public, read_split(manifest, private, receipt, "test"), media, prompts / "images"):
                gold_rows.append(gold)
                yield prompt
        write(bundle / "inputs.jsonl", prompt_rows())
        with TemporaryDirectory(dir=key.parent, prefix=".art02-grounding-key-") as private_tmp:
            private_bundle = Path(private_tmp) / "key"
            private_bundle.mkdir(mode=0o700)
            write(private_bundle / "answers.jsonl", gold_rows)
            write(private_bundle / "binding.json", [{
                "prompt_sha256": digest(bundle / "inputs.jsonl"),
                "answers_sha256": digest(private_bundle / "answers.jsonl"),
                "rows": SPLITS["test"][0] * 2, "groups": SPLITS["test"][1],
                "source_receipt_sha256": SOURCE_RECEIPT,
            }])
            private_bundle.rename(key)
        bundle.rename(prompts)


def decoded(value):
    def unique(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("Duplicate fields")
        return result
    if not isinstance(value, str) or len(value) > 256:
        return None
    try:
        answer = json.loads(value, object_pairs_hook=unique)
    except ValueError:
        return None
    if (not isinstance(answer, dict) or set(answer) != {"position", "count"}
            or not isinstance(answer["position"], str) or answer["position"] not in FLIP
            or type(answer["count"]) is not int or not 1 <= answer["count"] <= 4):
        return None
    return answer


def fixed_predictions(path, expected):
    result = {}
    for row in rows(path):
        ident = row["id"]
        if ident not in expected or ident in result or set(row) != {"id", "answer"}:
            raise ValueError("Predictions contain undeclared IDs, duplicates or fields")
        result[ident] = decoded(row["answer"])
    return result


def score_group(gold_pairs, predictions):
    totals = Counter()
    for gold_pair in gold_pairs:
        original, mirror = sorted(gold_pair, key=lambda row: row["view"], reverse=True)
        if original["view"] != "original" or mirror["view"] != "mirror":
            raise ValueError("Blind key must contain both original and mirror")
        a, b = (predictions.get(label["id"]) for label in (original, mirror))
        totals["pairs"] += 1
        totals["pair_exact"] += int(a == answer_fields(original) and b == answer_fields(mirror))
        totals["mirror_consistent"] += int(bool(a and b and b["position"] == FLIP[a["position"]] and a["count"] == b["count"]))
        for prediction, key in ((a, original), (b, mirror)):
            totals["images"] += 1
            totals["parse_or_missing"] += int(prediction is None)
            totals["count_exact"] += int(bool(prediction and prediction["count"] == key["count"]))
            totals["position_exact"] += int(bool(prediction and prediction["position"] == key["position"]))
    return totals


def intervals(group_effects, seed=271205, repeats=10000):
    rng = Random(seed)
    values = len(group_effects)
    samples = sorted(sum(rng.choices(group_effects, k=values)) / values for _ in range(repeats))
    return [samples[int(0.025 * repeats)], samples[int(0.975 * repeats) - 1]]


def score(key, key_pin, baseline, baseline_pin, adapted, adapted_pin, prior, prior_pin, receipt, receipt_pin, output):
    binding = json.loads(pinned(key / "binding.json", key_pin).read_bytes())
    if binding["source_receipt_sha256"] != SOURCE_RECEIPT:
        raise ValueError("Wrong original blind release")
    gold = list(rows(pinned(key / "answers.jsonl", binding["answers_sha256"])))
    expected = {row["id"] for row in gold}
    if len(gold) != SPLITS["test"][0] * 2 or len(expected) != len(gold):
        raise ValueError("Blind answer coverage changed")
    prediction_receipt = json.loads(pinned(receipt, receipt_pin).read_bytes())
    if (prediction_receipt["opening_gold"] is not False or prediction_receipt["cases"] != len(expected)
            or prediction_receipt["input_manifest_sha256"] != binding["prompt_sha256"]
            or prediction_receipt["sha256"] != {"base": baseline_pin, "adapter": adapted_pin}):
        raise ValueError("Native prediction receipt does not join both arms to the fixed blind inputs")
    grouped = defaultdict(lambda: defaultdict(list))
    for row in gold:
        grouped[row["group"]][row["pair"]].append(row)
    if len(grouped) != SPLITS["test"][1] or any(len(pair) != 2 for group in grouped.values() for pair in group.values()):
        raise ValueError("Blind key lost a layout family or pair")
    text = json.loads(pinned(prior, prior_pin).read_bytes())
    arms = {"base": fixed_predictions(pinned(baseline, baseline_pin), expected),
            "adapter": fixed_predictions(pinned(adapted, adapted_pin), expected),
            "text_only": {row["id"]: answer_fields(text[row["color"]]) for row in gold}}
    by_arm = {
        name: {g: score_group(grouped[g].values(), predictions) for g in sorted(grouped)}
        for name, predictions in arms.items()
    }
    metrics = ("pairs", "pair_exact", "mirror_consistent", "images", "parse_or_missing", "count_exact", "position_exact")
    total = {name: {metric: sum(c[metric] for c in counters.values()) for metric in metrics}
             for name, counters in by_arm.items()}
    effects = [by_arm["adapter"][g]["pair_exact"] / by_arm["adapter"][g]["pairs"] -
               by_arm["base"][g]["pair_exact"] / by_arm["base"][g]["pairs"] for g in sorted(grouped)]
    lift = sum(effects) / len(effects)
    ci = intervals(effects)
    count_loss = (total["base"].get("count_exact", 0) - total["adapter"].get("count_exact", 0)) / len(gold)
    write(output, [{
        "blind_rows": len(gold), "blind_groups": len(grouped), "binding_sha256": key_pin,
        "adapter_predictions_sha256": adapted_pin, "base_predictions_sha256": baseline_pin,
        "native_prediction_receipt_sha256": receipt_pin, "text_prior_sha256": prior_pin,
        "counts": total, "per_layout": by_arm,
        "pair_exact_macro_delta": lift, "paired_layout_bootstrap_95": ci, "count_accuracy_drop": count_loss,
        "grounding_gate": lift >= 0.08 and ci[0] > 0 and count_loss <= 0.02,
    }])


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="phase")
    train = sub.add_parser("prepare")
    blind = sub.add_parser("prepare-blind")
    for command in (train, blind):
        command.add_argument("release", type=Path)
        command.add_argument("annotations", type=Path)
        command.add_argument("output", type=Path)
    blind.add_argument("key_output", type=Path)
    assess = sub.add_parser("score")
    for name in ("key", "baseline", "adapter", "text_prior", "prediction_receipt", "output"):
        assess.add_argument(name, type=Path)
    for name in ("key", "baseline", "adapter", "prior", "prediction"):
        assess.add_argument(f"--{name}-sha", required=True)
    args = parser.parse_args()
    output = output_path(args.output)
    if args.phase == "prepare":
        prepare(args.release.resolve(strict=True), args.annotations.resolve(strict=True), output)
    elif args.phase == "prepare-blind":
        prepare_blind(args.release.resolve(strict=True), args.annotations.resolve(strict=True), output, output_path(args.key_output))
    else:
        score(args.key, args.key_sha, args.baseline, args.baseline_sha, args.adapter, args.adapter_sha,
              args.text_prior, args.prior_sha, args.prediction_receipt, args.prediction_sha, output)


if __name__ == "__main__":
    main()
