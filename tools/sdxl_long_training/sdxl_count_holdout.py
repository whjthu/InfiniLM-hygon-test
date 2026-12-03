"""Freeze identical prompts and score image counts at matched SDXL checkpoints."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from random import Random
import re

from coco_count_caption import plural
from data import identity
from half_lr_holdout import file_sha, pinned, raw_document


ARMS = {"control_cp80": 80, "count_cp80": 80, "count_cp96": 96}
CLASSES = ("apple", "banana", "baseball glove", "book", "bottle", "bowl", "carrot", "clock",
           "cup", "fork", "orange", "potted plant", "spoon", "teddy bear", "umbrella", "vase")
SCENES = ("an evenly lit pale gray studio background", "an evenly lit cream studio background")
PLAN = "sdxl-cohort-count-cp80-96-v1"


def freeze():
    samples = []
    for label in CLASSES:
        for index, scene in enumerate(SCENES, 1):
            seed = int(identity([PLAN, label, index])[:15], 16)
            for count in (2, 3, 4):
                name = plural(label)
                prompt = f"A realistic photograph of exactly {count} {name}, each fully visible and separate, against {scene}."
                samples.append({"id": f"{CLASSES.index(label)+1:02d}-{index}-{count}", "label": label, "count": count,
                                "scene": index, "seed": seed, "prompt": prompt})
    return {"schema": 1, "plan": PLAN, "sampling": {"resolution": [512, 512], "steps": 30,
            "scheduler": "EulerDiscreteScheduler", "guidance_scale": 7.5},
            "arms": ARMS, "samples": samples,
            "primary_comparison": ["control_cp80", "count_cp80"],
            "extra_dose_comparison": ["count_cp80", "count_cp96"]}


def checkpoint_anchors(control, candidate):
    from checkpoint import verify
    from holdout_denoising import checked_arm
    control, candidate = control.resolve(strict=True), candidate.resolve(strict=True)
    a, cfg_a = checked_arm(control)
    b, cfg_b = checked_arm(candidate)
    if a["step"] != "1194900.4214" or a["updates"] != 80 or b["updates"] != 96 or a["step"] == b["step"]:
        raise ValueError("Need completed original CP80 and independent candidate CP96 training")
    keys = ("weights", "weights_manifest_sha", "seed", "batch", "learning_rate", "resolution", "objective", "data_root")
    if any(cfg_a[k] != cfg_b[k] for k in keys) or cfg_b["save_steps"] != 16:
        raise ValueError("Fixed training recipe or required checkpoint interval differs")
    results = [json.loads((run / "result.json").read_bytes()) for run in (control, candidate)]
    if results[0]["initial_adapter_sha256"] != results[1]["initial_adapter_sha256"]:
        raise ValueError("Initial adapters differ between dose-matched arms")
    def batches(run):
        log = [json.loads(line) for line in (run / "loss.jsonl").read_bytes().splitlines()]
        selected = [row for row in log if "loss" in row and row["global_step"] <= 80]
        if [r["global_step"] for r in selected] != list(range(1, 81)):
            raise ValueError("Missing matched training step")
        return [r["batch_sha256"] for r in selected]
    if batches(control) != batches(candidate):
        raise ValueError("First 80 optimizer steps have different photo order")
    out = {}
    for name, step in ARMS.items():
        index = int(name != "control_cp80")
        run = (control, candidate)[index]
        cp = run / f"checkpoint-{step:07d}"
        receipt = verify(cp, results[index]["signature"])
        out[name] = {"step": step, "job": (a,b)[index]["step"], "path": str(cp),
                     "manifest_sha256": file_sha(cp / "checkpoint.json"),
                     "adapter_sha256": receipt["members"]["adapter.safetensors"]}
    return out


def read_slots(rows, valid, available=None):
    indexed = {}
    for row in rows:
        key = row["arm"], row["id"]
        if key not in valid or key in indexed:
            raise ValueError("Unplanned or duplicate arm/prompt")
        if available is not None:
            img = available.get(key)
            observed = row["observed_count"]
            if (img is None or img["status"] != "ok" or img["image_sha256"] != row["image_sha256"]
                    or (observed is not None and (type(observed) is not int or observed < 0))):
                raise ValueError("Annotation does not bind the exact rendered image or valid count")
        indexed[key] = row
    return indexed


def score(plan, plan_sha, render, render_sha, votes):
    if plan != freeze() or render["plan_sha256"] != plan_sha:
        raise ValueError("Expected the exact frozen count plan")
    samples = {row["id"]: row for row in plan["samples"]}
    if (render["arms"].keys() != ARMS.keys()
            or any(render["arms"][arm]["step"] != step for arm, step in ARMS.items())
            or render["arms"]["control_cp80"]["job"] != "1194900.4214"
            or render["arms"]["count_cp80"]["job"] != render["arms"]["count_cp96"]["job"]
            or render["arms"]["count_cp80"]["job"] in {"1194900.4214", "1194900.4275", "1194900.4293"}
            or not all(re.fullmatch(r"[a-f0-9]{64}", row["adapter_sha256"]) for row in render["arms"].values())):
        raise ValueError("CP80/CP96 arm or checkpoint identity differs")
    valid = {(arm, ident) for arm in ARMS for ident in samples}
    images = read_slots(render["rows"], valid)
    for (arm, ident), row in images.items():
        if (row["seed"] != samples[ident]["seed"] or row["status"] not in {"ok", "failed"}
                or (row["status"] == "ok" and not re.fullmatch(r"[a-f0-9]{64}", row["image_sha256"]))):
            raise ValueError("Actual rendering does not match the fixed slot")
    if len(votes) != 2 or len({v["reviewer"].strip().casefold() for v in votes}) != 2:
        raise ValueError("Need two distinct blind reviewers")
    if any(v["render_receipt_sha256"] != render_sha or v["blinded_to_arm"] is not True for v in votes):
        raise ValueError("Expected blind ratings for the exact rendered images")
    ratings = [read_slots(v["rows"], valid, images) for v in votes]
    results, success = {}, {}
    for arm in ARMS:
        counts, by_target = Counter(), Counter()
        for ident, p in samples.items():
            key = arm, ident
            image = images.get(key)
            a, b = (item.get(key) for item in ratings)
            if image is None:
                status = "missing"
            elif image["status"] == "failed":
                status = "render_failed"
            elif a is None or b is None:
                status = "unrated"
            else:
                status = "correct" if a["observed_count"] == b["observed_count"] == p["count"] else "incorrect_or_unclear"
            counts[status] += 1
            success[key] = status == "correct"
            by_target[p["count"]] += success[key]
        results[arm] = {"planned": len(samples), "correct_by_target": dict(by_target), "dispositions": dict(counts)}
    rng = Random(20261203)
    comparisons = {}
    for key in ("primary_comparison", "extra_dose_comparison"):
        left, right = plan[key]
        effects = [sum(int(success[right, ident])-int(success[left, ident])
                       for ident, p in samples.items() if p["label"] == label)/6 for label in CLASSES]
        draws = sorted(sum(rng.choices(effects, k=len(effects)))/len(effects) for _ in range(10000))
        comparisons[key] = {"delta": sum(effects)/len(effects), "category_bootstrap_ci95": [draws[249], draws[9749]]}
    return {"plan_sha256": plan_sha, "render_receipt_sha256": render_sha,
            "planned_per_arm": 96, "planned_per_target_count_per_arm": 32,
            "arms": results, "comparisons": comparisons, "clip_or_fid_verified": False}


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("output", type=Path)
    b = sub.add_parser("bind")
    b.add_argument("control", type=Path)
    b.add_argument("candidate", type=Path)
    s = sub.add_parser("score")
    for name in ("plan", "render_receipt", "review_a", "review_b"):
        s.add_argument(name, type=Path)
    s.add_argument("--plan-sha256", required=True)
    s.add_argument("--render-sha256", required=True)
    args = parser.parse_args()
    if args.action == "freeze":
        with args.output.open("xb") as stream:
            stream.write(raw_document(freeze()))
        result = {"plan_sha256": file_sha(args.output)}
    elif args.action == "bind":
        result = checkpoint_anchors(args.control, args.candidate)
    else:
        result = score(pinned(args.plan, args.plan_sha256), args.plan_sha256,
                       pinned(args.render_receipt, args.render_sha256), args.render_sha256,
                       [json.loads(path.read_bytes()) for path in (args.review_a, args.review_b)])
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
