"""Materialize numeric-reading TextVQA subsets from a frozen image-disjoint split."""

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


def question(row, split):
    if split == "test":
        return row["question"]
    user, answer = row["messages"]
    if (user["role"], answer["role"]) != ("user", "assistant") or not user["content"].startswith("<image>\n"):
        raise ValueError("Expected the original TextVQA conversation")
    return user["content"].removeprefix("<image>\n")


def build(original, output, expected_sha256):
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
        selected[split] = [row for row in rows if NUMERIC_QUESTION.search(question(row, split))]
        if len(selected[split]) < MINIMUM_ROWS[split]:
            raise ValueError(f"Numeric {split} needs {MINIMUM_ROWS[split]} rows, has {len(selected[split])}")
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
    result = dict(schema=1, model="minicpm", dataset_name=NAME, manifest_sha256=expected_sha256,
                  rows={split: len(rows) for split, rows in selected.items()},
                  groups={split: len(paths) for split, paths in media.items()}, outputs=outputs,
                  output_sha256={split: dataset.file_hash(output / name) for split, name in outputs.items()},
                  annotation_sha256=receipt["annotation_sha256"],
                  holdout_scope="Numeric-reading question pattern applied to the original answerless image-disjoint holdout",
                  official_test_split=False, selector=NUMERIC_QUESTION.pattern)
    dataset.write(target / "receipt.json", result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--original-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.original, args.output, args.original_sha256), sort_keys=True))


if __name__ == "__main__":
    main()
