"""Bind the SDXL 512 learning-rate comparison to frozen evaluation subjects."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from data import identity, sample_seeds


def raw_document(doc):
    return (json.dumps(doc, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def pinned(path, sha):
    raw = path.read_bytes()
    if not re.fullmatch(r"[a-f0-9]{64}", sha) or sha256(raw).hexdigest() != sha:
        raise ValueError(f"Expected exact frozen bytes for {path.name}")
    return json.loads(raw)


def anchors(original64, original_sha, admitted, admitted_sha):
    original = pinned(original64, original_sha)
    bound = pinned(admitted, admitted_sha)
    cfg = original["config"]
    if (cfg["resolution"] != 512 or original["admitted_sha256"] != admitted_sha
            or cfg["manifest_sha"] != bound["manifest_sha256"]
            or bound["scope"] != "pilot"
            or [len(bound[k]) for k in ("train", "dev", "test")] != [4000, 256, 256]):
        raise ValueError("Expected the original COCO4000 512-pixel pilot inputs")
    for field in ("id", "sha256", "group"):
        previous = {row[field] for phase in ("train", "dev") for row in bound[phase]}
        blind = {row[field] for row in bound["test"]}
        if len(blind) != 256 or previous & blind:
            raise ValueError("Blind dataset overlaps fitting or development")
    seed = cfg["seed"]
    ordered = sorted(bound["test"], key=lambda row: identity([seed, "blind-denoising-v1", row["id"]]))
    if len(original["samples"]) != 64 or original["samples"] != ordered[:64]:
        raise ValueError("Archived 64 test rows are not the exact prefix of the full blind cohort")
    metadata = {"schema": 1, "resolution": 512, "admitted_sha256": admitted_sha,
                "original64_sha256": original_sha, "seed": seed}
    denoising = dict(metadata, metric="denoising_mse", sample_identity_sha256=identity(ordered),
                     samples=[{**row, "seeds": list(sample_seeds(seed, -2, i))}
                              for i, row in enumerate(ordered)])
    generation = dict(metadata, metric="photo_generation", scheduler="EulerDiscreteScheduler",
                      steps=30, guidance_scale=7.5,
                      samples=[{"id": row["id"], "prompt": row["caption"],
                                "seed": int(identity([seed, "photo-generation-v1", row["id"]])[:15], 16)}
                               for row in original["samples"]])
    return {"generation64.json": generation, "matched-denoising256.json": denoising}


def freeze(original64, original_sha, admitted, admitted_sha, output=None):
    assets = anchors(original64, original_sha, admitted, admitted_sha)
    raw = {name: raw_document(value) for name, value in assets.items()}
    if output is not None:
        if output.exists():
            raise FileExistsError("Use a new immutable half-LR evaluation directory")
        with TemporaryDirectory(dir=output.parent, prefix=".half-lr-eval-") as temp:
            stage = Path(temp) / "evaluate"
            stage.mkdir()
            for name, content in raw.items():
                with (stage / name).open("xb") as stream:
                    stream.write(content)
            stage.rename(output)
    return {name: {"sha256": sha256(raw[name]).hexdigest(), "rows": len(doc["samples"])}
            for name, doc in assets.items()}


def value_rows(path, expected_sha, ids):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Paired arm output hash differs from its evaluation result")
    rows = {}
    for line in raw.splitlines():
        record = json.loads(line)
        ident = record["id"]
        if ident not in ids or ident in rows:
            raise ValueError("Unexpected or duplicated denoising result ID")
        value = record["mse"]
        if value is not None and (type(value) not in (float, int) or not isfinite(value) or value < 0
                                  or record.get("error") is not None):
            raise ValueError("Malformed per-image denoising result")
        rows[ident] = value
    return rows


def score_denoising(frozen, frozen_sha, evaluated, result_sha, control, half):
    reference = pinned(frozen, frozen_sha)
    if reference["metric"] != "denoising_mse" or len(reference["samples"]) != 256:
        raise ValueError("Expected the full 256-slot denoising anchor")
    result = pinned(evaluated / "result.json", result_sha)
    plan = pinned(evaluated / "plan.json", result["plan_sha256"])
    cfg = plan["config"]
    if (plan["admitted_sha256"] != reference["admitted_sha256"] or cfg["resolution"] != reference["resolution"]
            or cfg["seed"] != reference["seed"] or identity(plan["samples"]) != reference["sample_identity_sha256"]
            or plan["samples"] != [{k: v for k, v in row.items() if k != "seeds"} for row in reference["samples"]]
            or any(row["seeds"] != list(sample_seeds(cfg["seed"], -2, i))
                   for i, row in enumerate(reference["samples"]))):
        raise ValueError("Evaluation inputs, frozen order or matched noise differ")
    if control == half or set(plan["arms"]) != {control, half}:
        raise ValueError("Expected the exact two trained adapter arms")
    if (plan["arms"][control]["learning_rate"], plan["arms"][half]["learning_rate"]) != (1e-4, 5e-5):
        raise ValueError("Comparison is not the fixed half-LR experiment")
    order = [row["id"] for row in reference["samples"]]
    arms = [value_rows(evaluated / (arm + ".jsonl"), result["scores"][arm]["rows_sha256"], set(order))
            for arm in (control, half)]
    table = [(arms[0].get(ident), arms[1].get(ident)) for ident in order]
    pairs = [(a, b) for a, b in table if a is not None and b is not None]
    return {
        "planned_pairs": len(order), "valid_pairs": len(pairs),
        "control_failures": sum(a is None for a, _ in table),
        "half_lr_failures": sum(b is None for _, b in table),
        "control_mse_on_valid_pairs": sum(a for a, _ in pairs)/len(pairs) if pairs else None,
        "half_lr_mse_on_valid_pairs": sum(b for _, b in pairs)/len(pairs) if pairs else None,
        "mean_delta_on_valid_pairs": sum(b-a for a, b in pairs)/len(pairs) if pairs else None,
        "all_cases_scored": len(pairs) == len(order), "generation_verified": False,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    get = sub.add_parser("freeze")
    for field in ("original64", "admitted"):
        get.add_argument(field, type=Path)
    get.add_argument("--original-sha256", required=True)
    get.add_argument("--admitted-sha256", required=True)
    get.add_argument("--output", type=Path)
    score = sub.add_parser("score-denoising")
    score.add_argument("frozen", type=Path)
    score.add_argument("evaluated", type=Path)
    for field in ("frozen-sha256", "result-sha256", "control", "half"):
        score.add_argument("--"+field, required=True)
    args = parser.parse_args()
    if args.action == "freeze":
        result = freeze(args.original64, args.original_sha256, args.admitted, args.admitted_sha256, args.output)
    else:
        result = score_denoising(args.frozen, args.frozen_sha256, args.evaluated,
                                 args.result_sha256, args.control, args.half)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
