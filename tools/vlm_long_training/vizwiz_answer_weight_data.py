"""Freeze a VizWiz response-weight arm without changing data order or content."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from audio_release_preflight import checksum, pinned, under


PREFIXES = (
    "<image>\nGiven this image, is the following question answerable? Reply only answerable or unanswerable.\n",
    "<image>\nIs the following question answerable? Reply only answerable or unanswerable.\n",
)
STRATEGY = "answerable-direct-qa-assistant-weight-v1"


def weighted_rows(original, scale):
    if scale != 1.5:
        raise ValueError("The reviewed answerable-continuation weight must be 1.5")
    indexed = defaultdict(dict)
    rows = []
    for line in original.splitlines():
        row = json.loads(line)
        if set(row) != {"images", "messages"} or len(row["images"]) != 1:
            raise ValueError("The frozen joint profile has one image and one question")
        user, assistant = row["messages"]
        if (user["role"], assistant["role"]) != ("user", "assistant") or not all(
                set(message) == {"role", "content"} for message in (user, assistant)):
            raise ValueError("Only original two-turn homogeneous rows can be compared")
        question = user["content"]
        kind = "class" if question.startswith(PREFIXES) else "direct"
        source = indexed[row["images"][0]]
        if kind in source or not question.startswith("<image>\n"):
            raise ValueError("Expected exactly one original row of each kind per image")
        source[kind] = len(rows)
        rows.append(row)

    classes = Counter()
    indices = set()
    for source in indexed.values():
        if set(source) != {"class", "direct"}:
            raise ValueError("A photo is missing the original answerability-paired row")
        direct, tagged = rows[source["direct"]], rows[source["class"]]
        question, answer = direct["messages"]
        class_question, class_answer = tagged["messages"]
        status = class_answer["content"]
        prefix = next(part for part in PREFIXES if class_question["content"].startswith(part))
        if status not in {"answerable", "unanswerable"} or (
                class_question["content"][len(prefix):] != question["content"][len("<image>\n"):]):
            raise ValueError("Original paired question or answerability tag does not agree")
        if (answer["content"] == "unanswerable") != (status == "unanswerable"):
            raise ValueError("Original answerability metadata contradicts its direct answer")
        classes[status] += 1
        if status == "answerable":
            indices.add(source["direct"])
    result = []
    for i, row in enumerate(rows):
        if i in indices:
            user, assistant = row["messages"]
            row = {**row, "messages": [user, {**assistant, "loss_scale": scale}]}
        result.append(row)
    return result, dict(classes), len(indices)


def stage(project, claim):
    source = under(project, claim["original_data"])
    for name, digest in claim["original_pins"].items():
        pinned(under(source, name), digest)
    train = (source / "train.jsonl").read_bytes()
    original = json.loads((source / "data.json").read_bytes())
    new, classes, changed = weighted_rows(train, claim["assistant_loss_weight"])
    if len(new) != 24000 or classes != original["classes"]["train"] or changed != 8974:
        raise ValueError("Original 12,000 photos and 24,000 rows must remain in scope")
    run = (project / claim["run"]).resolve()
    if not run.is_relative_to(project) or run.exists():
        raise ValueError("The formal candidate must have a new output scope")
    raw = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in new).encode()
    receipt = {**original, "version": claim["id"], "jsonl_sha256": {
        **original["jsonl_sha256"], "train": sha256(raw).hexdigest()}, "response_weight": {
        "strategy": STRATEGY, "scale": claim["assistant_loss_weight"], "rows": changed,
        "original_train_sha256": claim["original_pins"]["train.jsonl"], "rewritten_media_files": 0,
    }}
    with TemporaryDirectory(prefix=".vizwiz-answerweight-", dir=run.parent) as temp:
        staged = Path(temp) / "data"
        staged.mkdir()
        for name in ("dev.jsonl", "media.json"):
            copyfile(source / name, staged / name)
            pinned(staged / name, claim["original_pins"][name])
        (staged / "train.jsonl").write_bytes(raw)
        (staged / "data.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
        run.mkdir(mode=0o700)
        staged.rename(run / "data")
    return {**receipt, "prepared_data_sha256": checksum(run / "data/data.json"), "slurm_submitted": False}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("claim", type=Path)
    parser.add_argument("--claim-sha256", required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    claim = json.loads(pinned(under(project, args.claim), args.claim_sha256).read_bytes())
    print(json.dumps(stage(project, claim), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
