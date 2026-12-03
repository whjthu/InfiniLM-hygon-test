"""Prepare isolated Swift training and answer-free evaluation views of a pinned classification intake."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile


def digest(path):
    from hashlib import sha256

    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def pinned(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 differs for {path.name}")
    return path


def under(project, name, *, existing=True):
    path = (project / name).resolve(strict=existing)
    if not path.is_relative_to(project) or path == project:
        raise ValueError(f"Expected a path below the shared project: {name}")
    return path


def available_intake(project, claim):
    stage = under(project, claim["intake"]) / "data"
    manifest = json.loads(pinned(stage / "data.json", claim["dataset_sha256"]).read_bytes())
    if manifest["model_key"] != "gemma" or manifest["rows"] != claim["rows"]:
        raise ValueError("Native dataset does not match the claimed model and splits")
    return stage, manifest


def prepare(project, claim):
    native, manifest = available_intake(project, claim)
    run = under(project, claim["run"], existing=False)
    runtime = pinned(under(project, claim["runtime"]), claim["runtime_sha256"])
    sources = {
        "data.json": native / "data.json",
        "media.json": pinned(native / "media.json", manifest["media_sha256"]),
        **{f"{split}.jsonl": pinned(native / f"{split}.jsonl", manifest["jsonl_sha256"][split])
           for split in ("train", "dev")},
    }
    if run.exists():
        raise FileExistsError("Claim output already exists; reconcile the original generation")
    with tempfile.TemporaryDirectory(dir=run.parent, prefix=".classification-train-") as work:
        new = Path(work) / "run"
        (new / "data").mkdir(parents=True)
        for name, path in sources.items():
            shutil.copyfile(path, new / "data" / name)
        shutil.copyfile(runtime, new / "runtime.json")
        run.mkdir(mode=0o700)
        (new / "runtime.json").rename(run / "runtime.json")
        (new / "data").rename(run / "data")
    return {"run": str(run), "data_sha256": claim["dataset_sha256"], "runtime_sha256": claim["runtime_sha256"],
            "files": sorted(sources), "includes_test_questions": False, "includes_blind_labels": False}


def blind_prompts(project, claim, output):
    native, manifest = available_intake(project, claim)
    expected = manifest["jsonl_sha256"]["test"]
    training_media = json.loads(pinned(native / "media.json", manifest["media_sha256"]).read_bytes())
    used_sha = {item["sha256"] for item in training_media.values()}
    result, seen = [], set()
    with pinned(native / "test.jsonl", expected).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["id"]
            if not isinstance(key, str) or not key or key in seen or set(row) != {"id", "images", "messages"}:
                raise ValueError("Invalid or duplicate held-out case")
            seen.add(key)
            message, = row["messages"]
            media, = row["images"]
            prefix = "<image>\n"
            if message["role"] != "user" or not message["content"].startswith(prefix):
                raise ValueError("The blind input must contain only the original unlabelled user prompt")
            question = message["content"].removeprefix(prefix)
            path = under(project, media)
            pin = digest(path)
            if not question or pin in used_sha:
                raise ValueError("Blind case has no question or potentially overlaps training")
            result.append({"question_id": key, "question": question,
                           "media": {"path": path.relative_to(project).as_posix(), "sha256": pin}})
    if len(result) != manifest["rows"]["test"]:
        raise ValueError("Blind prompt count differs from the published manifest")
    doc = {"schema": 1, "model": "gemma", "plan_sha256": expected, "prompts": result}
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(doc, stream, ensure_ascii=False, allow_nan=False, sort_keys=True)
        stream.write("\n")
    return {"output": str(output), "rows": len(result), "sha256": digest(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "prompts"))
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--claim", type=Path, required=True)
    parser.add_argument("--claim-sha256", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    claim = json.loads(pinned(under(project, args.claim), args.claim_sha256).read_bytes())
    if args.action == "stage":
        receipt = prepare(project, claim)
    else:
        if args.output is None:
            parser.error("Blind prompt run needs an explicit new output path")
        receipt = blind_prompts(project, claim, under(project, args.output, existing=False))
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
