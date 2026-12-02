"""Score GQA held-out predictions against exact publisher labels and two controls."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prepare_m01_textvqa import shared
from training_pipeline_contracts import need, relative_file


ARMS = ("baseline", "ce_control", "candidate")
METRIC = "gqa_spatial_exact_match_v1"


def digest(raw):
    return sha256(raw).hexdigest()


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def exact(root, identity):
    path = relative_file(root, identity["path"])
    raw = path.read_bytes()
    need(is_sha(identity["sha256"]) and digest(raw) == identity["sha256"], f"Bytes differ for {path.name}")
    return raw


def outcomes(raw, checkpoint, plan_sha, planned, gold):
    observed = {}
    for line in raw.splitlines():
        row = json.loads(line)
        key = row["question_id"]
        need(key in planned and key not in observed, "Duplicate or unplanned prediction")
        need(row["checkpoint_sha256"] == checkpoint and row["plan_sha256"] == plan_sha,
             "Prediction does not bind to frozen checkpoint and plan")
        status = row["status"]
        need(status in {"ok", "failed", "cap", "rejected"}, "Unsupported prediction outcome")
        answer = row.get("answer")
        if status == "ok":
            need(isinstance(answer, str), "Successful prediction lacks original answer")
        # Whitespace at the edge of a decoded string is removed. No aliases, answer extraction or substring credit.
        credit = int(status == "ok" and answer.strip() == gold[key])
        observed[key] = {"status": status, "correct": credit, "prediction_sha256": digest(line)}
    return {key: observed.get(key, {"status": "missing", "correct": 0}) for key in planned}


def paired_interval(planned, candidate, comparison, repetitions=2000, seed=20261202):
    groups = defaultdict(list)
    for key, row in planned.items():
        groups[row["group_id"]].append(candidate[key]["correct"] - comparison[key]["correct"])
    if len(groups) < 2:
        return None
    values = [(len(group), sum(group)) for _, group in sorted(groups.items())]
    rng = random.Random(seed)
    bootstrap = []
    for _ in range(repetitions):
        sample = rng.choices(values, k=len(values))
        bootstrap.append(sum(change for _, change in sample) / sum(count for count, _ in sample))
    bootstrap.sort()
    return [bootstrap[int(0.025 * repetitions)], bootstrap[min(repetitions - 1, int(0.975 * repetitions))]]


def load_plan(root, raw):
    plan = json.loads(raw)
    need(plan.get("schema") == 1 and plan.get("metric") == METRIC and plan.get("split") == "heldout",
         "Expected a frozen independent GQA plan")
    publisher = json.loads(exact(root, plan["gold"]))
    data = json.loads(exact(root, plan["training_media"]))
    training_assets = {str(row["asset_id"]) for row in data.values()}
    training_bytes = {row["sha256"] for row in data.values()}
    need(all(row["split"] in {"train", "dev"} for row in data.values()), "Unexpected split in training media")
    planned, gold = {}, {}
    images, digest_groups = {}, {}
    for row in plan["samples"]:
        key, image = row["question_id"], row["image_id"]
        need(isinstance(key, str) and key in publisher and key not in planned and isinstance(image, str),
             "Held-out samples require unique publisher question IDs")
        image_identity = row["media"]
        image_sha = image_identity["sha256"]
        need(image not in training_assets and image_sha not in training_bytes,
             "Held-out media overlaps the training or development manifest")
        need(str(publisher[key]["imageId"]) == image and isinstance(row["group_id"], str) and row["group_id"],
             "Held-out source image or group does not match")
        need(publisher[key].get("types", {}).get("semantic") == "rel", "Expected a published GQA relation question")
        if image not in images:
            exact(root, image_identity)
            images[image] = (image_identity, row["group_id"])
            need(digest_groups.setdefault(image_sha, row["group_id"]) == row["group_id"],
                 "Duplicate image bytes must stay in one group")
        else:
            need(images[image] == (image_identity, row["group_id"]),
                 "One source image cannot point to multiple blobs or groups")
        answer = publisher[key]["answer"]
        need(isinstance(answer, str) and answer.strip(), "Publisher answer is missing")
        planned[key], gold[key] = row, answer.strip()
    need(planned, "Empty held-out plan")
    return planned, gold


def compare(root, plan_raw, inputs_raw):
    planned, gold = load_plan(root, plan_raw)
    plan_sha = digest(plan_raw)
    manifest = json.loads(inputs_raw)
    need(manifest.get("schema") == 1 and manifest.get("plan_sha256") == plan_sha and set(manifest["arms"]) == set(ARMS),
         "Require the same frozen plan and all three model arms")
    records = {}
    summaries = {}
    checkpoints = set()
    for arm in ARMS:
        identity = manifest["arms"][arm]
        checkpoint = identity["checkpoint_sha256"]
        need(is_sha(checkpoint) and checkpoint not in checkpoints, "Each model arm needs its own frozen checkpoint")
        checkpoints.add(checkpoint)
        payload = exact(root, identity["prediction"])
        rows = outcomes(payload, checkpoint, plan_sha, planned, gold)
        records[arm] = rows
        summaries[arm] = {"accuracy": sum(row["correct"] for row in rows.values()) / len(planned),
                          "outcomes": dict(Counter(row["status"] for row in rows.values())),
                          "checkpoint_sha256": checkpoint, "predictions_sha256": digest(payload)}
    comparisons = {arm: {"accuracy_difference": summaries["candidate"]["accuracy"] - summaries[arm]["accuracy"],
                        "paired_group_95_ci": paired_interval(planned, records["candidate"], records[arm])}
                   for arm in ARMS[:-1]}
    return {"schema": 1, "metric": METRIC, "plan_sha256": plan_sha, "predictions_manifest_sha256": digest(inputs_raw),
            "planned": len(planned), "groups": len({row["group_id"] for row in planned.values()}),
            "arms": summaries, "candidate_comparisons": comparisons, "samples": records}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--shared-root", type=Path, required=True)
    parser.add_argument("--plan", required=True, help="Plan path relative to shared root")
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--predictions", required=True, help="Prediction manifest path relative to shared root")
    parser.add_argument("--predictions-sha256", required=True)
    parser.add_argument("--output", required=True, help="New report path relative to shared root")
    args = parser.parse_args()
    root = args.shared_root.resolve(strict=True)
    shared(root)
    plan = exact(root, {"path": args.plan, "sha256": args.plan_sha256})
    inputs = exact(root, {"path": args.predictions, "sha256": args.predictions_sha256})
    output = relative_file(root, args.output, exists=False)
    result = compare(root, plan, inputs)
    shared(output.parent)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    print(json.dumps({key: val for key, val in result.items() if key != "samples"}, allow_nan=False))


if __name__ == "__main__":
    main()
