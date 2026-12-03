"""Materialize the official GSM8K training corpus for the project Swift runner."""

from argparse import ArgumentParser
from decimal import Decimal
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from prepare_llm_training_smoke import REVISION, SOURCE, SOURCE_COUNT, SOURCE_SHA256, parse, sha

DEV_COUNT = 512
TEST_COUNT = 1319
NUMBER = re.compile(r"-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?\Z")
TEST_SOURCE = SOURCE.replace("/train.jsonl", "/test.jsonl")
TEST_PARQUET_SOURCE = "https://huggingface.co/datasets/openai/gsm8k/blob/main/main/test-00000-of-00001.parquet"
TEST_PARQUET_SHA256 = "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"


def answer_number(value):
    answer = value.strip().splitlines()
    if not answer or not answer[-1].startswith("#### "):
        return None
    raw = answer[-1][5:].strip()
    return Decimal(raw.replace(",", "")) if NUMBER.fullmatch(raw) else None


def unique_records(raw, source_count):
    records = {}
    for key, question, answer in parse(raw, source_count):
        if key in records or answer_number(answer) is None:
            raise ValueError("Unexpected duplicate question or invalid reference answer")
        records[key] = (question, answer)
    return records


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def jsonl(rows):
    return b"".join(json_bytes(row) + b"\n" for row in rows)


def split_train(records):
    keys = sorted(records, key=lambda key: (sha(("gemma-gsm8k-v1:" + key).encode()), key))
    if len(keys) != SOURCE_COUNT:
        raise ValueError("Training source row count changed")
    return {"train": keys[DEV_COUNT:], "dev": keys[:DEV_COUNT]}


def supervised_row(record):
    question, answer = record
    return {"messages": [
        {"role": "user", "content": question + "\nGive your solution and put the final numeric answer on its own line after ####."},
        {"role": "assistant", "content": answer},
    ]}


def freeze(train_raw, test_raw=None, test_sha256=None, *, test_source=TEST_SOURCE, test_artifact_sha256=None):
    if sha(train_raw) != SOURCE_SHA256:
        raise ValueError("Official training-source checksum changed")
    records = unique_records(train_raw, SOURCE_COUNT)
    split_keys = split_train(records)
    files = {
        f"data/{split}.jsonl": jsonl(supervised_row(records[key]) for key in keys)
        for split, keys in split_keys.items()
    }
    files["data/media.json"] = b"{}\n"
    files["data/row-provenance.jsonl"] = jsonl(
        {"split": split, "id": key} for split, keys in split_keys.items() for key in keys
    )
    data = {
        "schema": 1,
        "source": "OpenAI GSM8K",
        "source_url": SOURCE,
        "license": "MIT",
        "version": "gemma-gsm8k-full-sft-v1",
        "model_key": "gemma",
        "rows": {split: len(keys) for split, keys in split_keys.items()},
        "images": {split: 0 for split in split_keys},
        "source_sha256": {"train": SOURCE_SHA256},
        "jsonl_sha256": {split: sha(files[f"data/{split}.jsonl"]) for split in split_keys},
        "media_sha256": sha(files["data/media.json"]),
        "provenance_sha256": sha(files["data/row-provenance.jsonl"]),
    }
    files["data/data.json"] = json_bytes(data) + b"\n"
    evaluation = {"state": "awaiting_separate_official_test_source", "rows": 0}
    if test_raw is not None:
        if sha(test_raw) != test_sha256:
            raise ValueError("Expected independently pinned official test data")
        test = unique_records(test_raw, TEST_COUNT)
        if records.keys() & test.keys():
            raise ValueError("Official test contains a normalized training question")
        files["evaluation/prompts.jsonl"] = jsonl(
            {"id": key, "messages": supervised_row(record)["messages"][:1]} for key, record in sorted(test.items())
        )
        files["evaluation/references.jsonl"] = jsonl(
            {"id": key, "answer": str(answer_number(record[1]))} for key, record in sorted(test.items())
        )
        evaluation = {"state": "frozen", "rows": len(test), "source": test_source,
                      "source_sha256": test_sha256, "prompts_sha256": sha(files["evaluation/prompts.jsonl"]),
                      "references_sha256": sha(files["evaluation/references.jsonl"])}
        if test_artifact_sha256:
            evaluation["source_artifact_sha256"] = test_artifact_sha256
    receipt = {"schema": 1, "data": data, "original_revision": REVISION,
               "training_receipt_sha256": sha(files["data/data.json"]), "evaluation": evaluation}
    files["receipt.json"] = json_bytes(receipt) + b"\n"
    return receipt, files


def publish(output, files):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".gemma-gsm8k-") as tmp:
        staged = Path(tmp) / "bundle"
        for name, value in files.items():
            file = staged / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(value)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staged.rename(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("train_source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--test-source", type=Path)
    parser.add_argument("--test-sha256")
    parser.add_argument("--evaluation-only", action="store_true")
    args = parser.parse_args()
    if (args.test_source is None) != (args.test_sha256 is None):
        parser.error("Provide test source and its independent SHA together")
    if args.evaluation_only and args.test_source is None:
        parser.error("Evaluation-only output requires the official test artifact")
    test = args.test_source.read_bytes() if args.test_source else None
    source, source_sha, artifact_sha = TEST_SOURCE, args.test_sha256, None
    if args.test_source is not None and args.test_source.suffix == ".parquet":
        if args.test_sha256 != TEST_PARQUET_SHA256 or sha(test) != TEST_PARQUET_SHA256:
            raise ValueError("Official evaluation Parquet SHA differs")
        from io import BytesIO
        from pyarrow.parquet import read_table

        table = read_table(BytesIO(test), columns=["question", "answer"])
        test = jsonl(table.to_pylist())
        source, source_sha, artifact_sha = TEST_PARQUET_SOURCE, sha(test), TEST_PARQUET_SHA256
    receipt, files = freeze(args.train_source.read_bytes(), test, source_sha, test_source=source,
                            test_artifact_sha256=artifact_sha)
    if args.evaluation_only:
        files = {name.removeprefix("evaluation/"): data for name, data in files.items()
                 if name == "receipt.json" or name.startswith("evaluation/")}
    publish(args.output, files)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
