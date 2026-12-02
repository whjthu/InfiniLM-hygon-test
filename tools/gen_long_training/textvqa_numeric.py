"""Materialize specialized TextVQA subsets from a frozen image-disjoint split."""

from argparse import ArgumentParser
from pathlib import Path
import json
import re

import dataset


NAME = "TextVQA 0.5.1 numeric reading"
NUMERIC_QUESTION = re.compile(
    r"\b(?:how (?:much|many|old|far|long|fast|heavy|tall|high|hot|cold)|"
    r"address|phone|telephone|zip code|postal code|price|cost|number|year|date|time|"
    r"speed|percent(?:age)?|weight|height|distance|size|route|volume|capacity|"
    r"rating|score|temperature|clock)\b", re.IGNORECASE,
)
MINIMUM_ROWS = {"train": 800, "dev": 60, "test": 100}
PROFILES = {
    "numeric": (NAME, NUMERIC_QUESTION),
    "brand": ("TextVQA 0.5.1 brand reading", re.compile(r"\b(?:brand|company|manufacturer|logo|make of the)\b", re.I)),
    "publication": ("TextVQA 0.5.1 publication reading", re.compile(
        r"\b(?:title|author|publisher|book name|album|magazine|newspaper)\b", re.I)),
    "lettering": ("TextVQA 0.5.1 lettering transcription", re.compile(
        r"\b(?:(?:what|which) (?:word|words|letters?|phrase|text|message|writing)|what does (?:the|this) .{0,35}\bsay)\b", re.I)),
    "orientation": ("TextVQA 0.5.1 spatial text reading", re.compile(
        r"\b(?:top|bottom|above|below|left|right)\b.*\b(?:says?|word|letters?|text|writing)\b|"
        r"\b(?:says?|word|letters?|text|writing)\b.*\b(?:top|bottom|above|below|left|right)\b", re.I)),
}
DATASET_NAMES = {name for name, _ in PROFILES.values()}


def question(row, split):
    if split == "test":
        return row["question"]
    user, answer = row["messages"]
    if (user["role"], answer["role"]) != ("user", "assistant") or not user["content"].startswith("<image>\n"):
        raise ValueError("Expected the original TextVQA conversation")
    return user["content"].removeprefix("<image>\n")


def build(original, output, expected_sha256, *, profile="numeric", minimum_rows=None):
    name, selector = PROFILES[profile]
    requirements = MINIMUM_ROWS if minimum_rows is None else minimum_rows
    original = original.resolve(strict=True)
    output = output.resolve()
    receipt_path = dataset.pinned(original, "dataset/receipt.json", expected_sha256)
    receipt = json.loads(receipt_path.read_bytes())
    if receipt["dataset_name"] != "TextVQA 0.5.1 OCR":
        raise ValueError("Expected the independently frozen TextVQA split")
    selected, media = {}, {}
    for split in dataset.SPLITS:
        source = dataset.pinned(original, receipt["outputs"][split], receipt["output_sha256"][split])
        rows = dataset.read_manifest(source)
        if len(rows) != receipt["rows"][split]:
            raise ValueError(f"Incomplete original {split} split")
        selected[split] = [row for row in rows if selector.search(question(row, split))]
        if len(selected[split]) < requirements[split]:
            raise ValueError(f"{profile} {split} needs {requirements[split]} rows, has {len(selected[split])}")
        if split == "test" and any(set(row) != {"question_id", "image", "image_id", "question", "image_sha256"}
                                   for row in selected[split]):
            raise ValueError("Holdout must contain input fields only")
        media[split] = {row["image"] if split == "test" else row["images"][0] for row in selected[split]}
    all_paths = set().union(*media.values())
    if len(all_paths) != sum(map(len, media.values())) or any(not Path(p).is_absolute() for p in all_paths):
        raise ValueError("Original image isolation was lost")

    target = output / "dataset"
    target.mkdir(parents=True, exist_ok=False)
    outputs = {}
    for split, rows in selected.items():
        filename = "heldout-answerless.jsonl" if split == "test" else split + ".jsonl"
        dataset.write_rows(target / filename, rows)
        outputs[split] = "dataset/" + filename
    result = dict(schema=1, model="minicpm", dataset_name=name, manifest_sha256=expected_sha256,
                  rows={split: len(rows) for split, rows in selected.items()},
                  groups={split: len(paths) for split, paths in media.items()}, outputs=outputs,
                  output_sha256={split: dataset.file_hash(output / name) for split, name in outputs.items()},
                  annotation_sha256=receipt["annotation_sha256"],
                  holdout_scope=f"{profile} question pattern applied to the original answerless image-disjoint holdout",
                  official_test_split=False, selector=selector.pattern)
    dataset.write(target / "receipt.json", result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--original-sha256", required=True)
    parser.add_argument("--profile", choices=PROFILES, default="numeric")
    args = parser.parse_args()
    print(json.dumps(build(args.original, args.output, args.original_sha256, profile=args.profile), sort_keys=True))


if __name__ == "__main__":
    main()
