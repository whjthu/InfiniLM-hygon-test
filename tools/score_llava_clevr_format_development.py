"""Score the frozen CLEVR prompt comparison without exporting predictions or gold."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from prepare_llava_clevr_format_development import read, wire


REFERENCES = "fe7c737a1697bc18ed800fe9a5d7876092e6e6d80ab0ba9ee239552e7a9be7d8"
WEIGHTS = ("base", "cp25")
VARIANTS = ("original", "compact")
NUMBERS = dict(zip("one two three four five six seven eight nine ten".split(), range(1,11), strict=True))
COLORS = "gray|red|blue|green|brown|purple|cyan|yellow"
SHAPES = "cube|sphere|cylinder"
OBJECT = re.compile(rf"(?P<count>10|[1-9]|{'|'.join(NUMBERS)})\s+(?P<color>{COLORS})\s+(?P<shape>{SHAPES})s?", re.I)
SEPARATOR = re.compile(r"\s*(?:;|,\s*(?:and\s+)?|\band\b)\s*", re.I)
TERMINAL = {"eos", "stop", "cap", "error"}
CELLS = {(weight, variant, pair) for weight in WEIGHTS for variant in VARIANTS for pair in range(16)}


def counts(text):
    """Apply the same complete-list grammar to either prompt."""
    if type(text) is not str or not 0 < len(text) <= 8192:
        return None
    text = text.strip().lower()
    if "\n" in text or "\r" in text:
        return None
    text = re.sub(r"^(?:there (?:are|is)|the image (?:shows|contains)|the visible objects are:)\s*", "", text, count=1)
    if text.endswith("."):
        text = text[:-1].rstrip()
    result = {}
    for group in SEPARATOR.split(text):
        match = OBJECT.fullmatch(group.strip())
        if match is None:
            return None
        key = (match["color"], match["shape"])
        if key in result:
            return None
        n = match["count"]
        result[key] = int(n) if n.isascii() and n.isdecimal() else NUMBERS[n]
    if not 3 <= sum(result.values()) <= 10:
        return None
    return result


def gold(scope_root, references_file):
    scope = json.loads(read(scope_root, "SCOPE.json", 16 << 10))
    if scope["schema"] != "llava.clevr.format_development.v1" or scope["image_count"] != 16:
        raise ValueError("wrong prospective development scope")
    image_roster = json.loads(read(scope_root, "IMAGES.json", 32 << 10, scope["images_SHA256"]))
    raw = read(references_file.parent, references_file.name, 128 << 10, REFERENCES)
    refs = [json.loads(line) for line in raw.splitlines()]
    aligned = {row["image_sha256"]: counts(row["reference"]) for row in refs if row["group"] == "dev"}
    if ([r["pair"] for r in image_roster] != list(range(16)) or len(aligned) != 16
            or set(aligned) != {r["SHA256"] for r in image_roster} or any(item is None for item in aligned.values())):
        raise ValueError("development reference inventory, parse or image binding differs")
    return [aligned[row["SHA256"]] for row in image_roster]


def summarize(expected, rows):
    observed = {}
    for row in rows:
        key = (row["weight"], row["variant"], row["pair"])
        if key not in CELLS or key in observed or row["outcome"] not in TERMINAL or type(row["pair"]) is not int:
            raise ValueError("unexpected or duplicate prediction cell")
        n = row["generated_positions"]
        if row["outcome"] != "error" and (type(n) is not int or not 1 <= n <= 128):
            raise ValueError("invalid decoded position count")
        if row["outcome"] == "cap" and n != 128:
            raise ValueError("cap claim without the full continuation")
        observed[key] = row
    result = {}
    for weight in WEIGHTS:
        for variant in VARIANTS:
            out = Counter()
            exact_pairs = []
            for pair in range(16):
                row = observed.get((weight, variant, pair))
                state = row["outcome"] if row else "missing"
                out[state] += 1
                parsed = counts(row["text"]) if row and state in {"eos", "stop"} else None
                if parsed is not None:
                    out["complete_parse"] += 1
                if parsed == expected[pair]:
                    exact_pairs.append(pair)
            result[f"{weight}.{variant}"] = {"planned":16,"exact_success":len(exact_pairs),
                "exact_pair_ordinals":exact_pairs, **{key:out[key] for key in (*sorted(TERMINAL),"missing","complete_parse")}}
    return dict(scope="development_only", planned=64, observed=len(observed), per_arm=result,
                primary="same complete object-count list on a native EOS or validated stop; cap/error/missing fail")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, type=Path)
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    expected = gold(args.scope, args.references)
    if args.predictions is None:
        report = dict(reference_pairs_verified=len(expected), predictions_read=0)
    else:
        raw = read(args.predictions.parent, args.predictions.name, 1 << 20)
        report = summarize(expected, [json.loads(line) for line in raw.splitlines()])
    print(wire(report).decode(), end="")


if __name__ == "__main__":
    main()
