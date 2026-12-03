"""Summarize exact matched-caption generation ratings with full denominators."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re

from half_lr_holdout import pinned


ARMS = ("control", "half_lr")
METRIC = "blind_caption_fidelity_binary_v1"


def keyed(rows, planned):
    indexed = {}
    for row in rows:
        key = row["arm"], row["id"]
        if key not in planned or key in indexed:
            raise ValueError("Unknown or duplicate arm/caption slot")
        indexed[key] = row
    return indexed


def score(anchor, anchor_sha, receipt, receipt_sha, votes):
    prompts = {row["id"]: row for row in anchor["samples"]}
    if anchor["metric"] != "photo_generation" or len(anchor["samples"]) != 64 or len(prompts) != 64:
        raise ValueError("Expected the exact 64-caption generation anchor")
    if (receipt["anchor_sha256"] != anchor_sha or receipt["arms"].keys() != set(ARMS)
            or receipt["arms"]["control"]["step"] != "1194900.4214"
            or receipt["arms"]["half_lr"]["step"] == "1194900.4214"
            or not all(re.fullmatch(r"\d+\.\d+", row["step"])
                       and re.fullmatch(r"[0-9a-f]{64}", row["adapter_sha256"])
                       for row in receipt["arms"].values())):
        raise ValueError("Expected frozen distinct control and half-LR adapters")
    planned = {(arm, ident) for arm in ARMS for ident in prompts}
    renders = keyed(receipt["rows"], planned)
    for (_, ident), row in renders.items():
        if (row["seed"] != prompts[ident]["seed"] or row["status"] not in {"ok", "failed"}
                or row["status"] == "ok" and not re.fullmatch(r"[a-f0-9]{64}", row["image_sha256"])):
            raise ValueError("Render seed, status or PNG hash differs")
    if len(votes) != 2 or len({v["reviewer"].strip().casefold() for v in votes}) != 2:
        raise ValueError("Require two distinct blind reviewers")
    marked = []
    for vote in votes:
        if (vote["metric"] != METRIC or vote["render_receipt_sha256"] != receipt_sha
                or vote["blinded_to_arm"] is not True or not vote["reviewer"].strip()):
            raise ValueError("Expected pinned blinded caption-fidelity annotations")
        indexed = keyed(vote["rows"], planned)
        for key, item in indexed.items():
            actual = renders.get(key)
            if (actual is None or actual["status"] != "ok" or item["image_sha256"] != actual["image_sha256"]
                    or type(item["usable"]) is not bool or type(item["caption_match"]) is not bool
                    or (item["caption_match"] and not item["usable"])):
                raise ValueError("Review does not match the rendered image or rubric")
        marked.append(indexed)
    result = {}
    scores = {}
    for arm in ARMS:
        row_statuses = {}
        for ident in prompts:
            key = arm, ident
            image = renders.get(key)
            ratings = [index.get(key) for index in marked]
            if image is None:
                status = "missing"
            elif image["status"] != "ok":
                status = "render_failed"
            elif any(rating is None for rating in ratings):
                status = "unrated"
            elif all(rating["caption_match"] for rating in ratings):
                status = "pass"
            else:
                status = "no_consensus_on_caption_match"
            row_statuses[ident] = status
        scores[arm] = row_statuses
        result[arm] = {"planned": 64, "caption_matches": sum(s == "pass" for s in row_statuses.values()),
                       "status_counts": {k: sum(v == k for v in row_statuses.values()) for k in sorted(set(row_statuses.values()))}}
    differences = [int(scores["half_lr"][ident] == "pass")-int(scores["control"][ident] == "pass") for ident in prompts]
    return {"metric": METRIC, "planned_pairs": 64, "arms": result, "paired_caption_match_delta": sum(differences)/64,
            "unrated_cases": sum(value["status_counts"].get("unrated", 0) for value in result.values()),
            "render_receipt_sha256": receipt_sha, "anchor_sha256": anchor_sha,
            "clip_or_fid_verified": False}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("anchor", type=Path)
    parser.add_argument("render_receipt", type=Path)
    parser.add_argument("review_a", type=Path)
    parser.add_argument("review_b", type=Path)
    parser.add_argument("--anchor-sha256", required=True)
    parser.add_argument("--receipt-sha256", required=True)
    args = parser.parse_args()
    review_bytes = [path.read_bytes() for path in (args.review_a, args.review_b)]
    result = score(pinned(args.anchor, args.anchor_sha256), args.anchor_sha256,
                   pinned(args.render_receipt, args.receipt_sha256), args.receipt_sha256,
                   [json.loads(raw) for raw in review_bytes])
    result["annotation_sha256"] = [sha256(raw).hexdigest() for raw in review_bytes]
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
