"""Freeze real GSM8K inputs for a multi-process optimizer smoke test."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import unicodedata
from pathlib import Path

REVISION = "b0bb162abedc65e1fdd8e93ed090fd7598ee68bc"
RELATIVE_SOURCE = "grade_school_math/data/train.jsonl"
SOURCE = f"https://raw.githubusercontent.com/openai/grade-school-math/{REVISION}/{RELATIVE_SOURCE}"
MIRROR = f"https://cdn.jsdelivr.net/gh/openai/grade-school-math@{REVISION}/{RELATIVE_SOURCE}"
SOURCE_SHA256 = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
SOURCE_COUNT = 7473
COUNTS = {"train": 256, "dev": 64}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalized_question(question: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def parse(raw: bytes, expected: int) -> list[tuple[str, str, str]]:
    rows = []
    for line in raw.splitlines():
        record = json.loads(line)
        question, answer = record["question"].strip(), record["answer"].strip()
        answer_key = answer.rsplit("\n", 1)[-1]
        if not question or not answer_key.startswith("#### ") or not answer_key[5:].strip():
            raise ValueError("Invalid GSM8K record")
        rows.append((sha(normalized_question(question).encode("utf-8")), question, answer))
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} GSM8K rows, got {len(rows)}")
    return rows


def pack(rows: list[tuple[str, str, str]]) -> bytes:
    encoded = []
    for question_id, question, answer in rows:
        encoded.append(json.dumps({
            "id": question_id,
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ],
        }, ensure_ascii=False, separators=(",", ":")))
    return ("\n".join(encoded) + "\n").encode("utf-8")


def freeze(raw_train: bytes) -> tuple[dict, dict[str, bytes]]:
    if sha(raw_train) != SOURCE_SHA256:
        raise ValueError("Published GSM8K training-source SHA differs")
    train = parse(raw_train, SOURCE_COUNT)
    eligible = {}
    for row in train:
        eligible.setdefault(row[0], row)
    ranked = [
        eligible[key]
        for key in sorted(eligible, key=lambda key: (sha(("llm-training-smoke-v1:" + key).encode()), key))
    ]
    train_end = COUNTS["train"]
    dev_end = train_end + COUNTS["dev"]
    if len(ranked) < dev_end:
        raise ValueError("Too few distinct train-source questions")
    split_rows = {"train": ranked[:train_end], "dev": ranked[train_end:dev_end]}
    data = {f"{split}.jsonl": pack(rows) for split, rows in split_rows.items()}
    receipt = {
        "schema": "infinilm.llm-training-smoke-data/v1",
        "purpose": "technical_optimizer_and_resume_smoke",
        "source": SOURCE,
        "license": "MIT",
        "source_rows": SOURCE_COUNT,
        "source_sha256": SOURCE_SHA256,
        "eligible_train_questions": len(eligible),
        "official_test_opened": False,
        "split_isolation": "exact_normalized_question_groups_within_official_train",
        "splits": {
            split: {"rows": len(rows), "sha256": sha(data[f"{split}.jsonl"])}
            for split, rows in split_rows.items()
        },
    }
    return receipt, data


def publish(output: Path, receipt: dict, data: dict[str, bytes]) -> None:
    receipt_bytes = (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode()
    files = {"receipt.json": receipt_bytes, **data}
    if output.exists():
        if all((output / name).is_file() and (output / name).read_bytes() == raw for name, raw in files.items()):
            return
        raise FileExistsError(f"Different artifact already exists at {output}")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".llm-smoke-") as temp:
        staged = Path(temp) / "output"
        staged.mkdir()
        for name, raw in files.items():
            (staged / name).write_bytes(raw)
        try:
            staged.rename(output)
        except OSError:
            if not all((output / name).is_file() and (output / name).read_bytes() == raw for name, raw in files.items()):
                raise


def fetch() -> bytes:
    errors = []
    for url in (SOURCE, MIRROR):
        try:
            result = subprocess.run(
                ["curl", "--fail", "--location", "--silent", "--show-error", "--max-time", "27",
                 "--max-filesize", "10000000", "--proto", "=https", url],
                check=True, capture_output=True, timeout=29,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            errors.append(str(error))
            continue
        if sha(result.stdout) == SOURCE_SHA256:
            return result.stdout
        errors.append(f"SHA mismatch at {url}")
    raise ValueError("Could not verify the fixed GSM8K source: " + " | ".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    receipt, data = freeze(fetch())
    publish(args.output, receipt, data)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
