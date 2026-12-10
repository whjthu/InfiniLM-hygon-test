"""Acquire small, auditable subsets of public real-input benchmarks."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


VIEWER = "https://datasets-server.huggingface.co/rows"
LONG = "zai-org/LongBench-v2"
CHAT = "allenai/WildChat-1M"


def rows(dataset, offset, length):
    query = urlencode(dict(dataset=dataset, config="default", split="train", offset=offset, length=length))
    with urlopen(f"{VIEWER}?{query}", timeout=75) as response:
        data = json.load(response)
    return [item for item in data["rows"] if not item["truncated_cells"]]


def build():
    chat = []
    chat_hashes = set()
    for item in rows(CHAT, 0, 25):
        row = item["row"]
        if row["toxic"] or row["redacted"] or row["language"] not in ("English", "Chinese"):
            continue
        conversation = row["conversation"]
        if len(conversation) < 2 or conversation[0]["role"] != "user" or conversation[1]["role"] != "assistant":
            continue
        prompt = conversation[0]["content"]
        fingerprint = hashlib.sha256(prompt.encode()).hexdigest()
        if fingerprint in chat_hashes or len(prompt) < 100 or len(conversation[1]["content"]) < 800:
            continue
        chat_hashes.add(fingerprint)
        chat.append({"id": f"wildchat-{item['row_idx']}", "prompt": prompt, "dataset": CHAT,
                     "row": item["row_idx"], "reference_chars": len(conversation[1]["content"])})
    if len(chat) < 6:
        raise ValueError(f"Expected at least six complete, distinct chat turns, got {len(chat)}")

    long = []
    for offset in (1, 5, 9, 13):
        for item in rows(LONG, offset, 2):
            row = item["row"]
            if row["length"] != "short" or not 40000 <= len(row["context"]) <= 350000:
                continue
            choices = "\n".join(f"{label}. {row[f'choice_{label}']}" for label in "ABCD")
            suffix = (f"\n\nQuestion: {row['question']}\n{choices}\n"
                      "Reply with a single choice letter (A, B, C or D).")
            long.append({"id": row["_id"], "dataset": LONG, "row": item["row_idx"], "domain": row["domain"],
                         "context": row["context"], "suffix": suffix, "answer": row["answer"]})
    if not long:
        raise ValueError("No complete short-band LongBench-v2 documents were returned")
    long.sort(key=lambda row: (len(row["context"]), row["row"]))
    return {"chat": chat[:8], "long": long[:3]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = build()
    raw = (json.dumps(result, ensure_ascii=False) + "\n").encode()
    args.output.write_bytes(raw)
    print(json.dumps({"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
                      "sample_ids": {k: [x["id"] for x in v] for k, v in result.items()}}))
