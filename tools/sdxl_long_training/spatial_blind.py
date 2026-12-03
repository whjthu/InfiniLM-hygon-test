"""Freeze paired spatial prompts, prepare blind review, and score all planned slots."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from hmac import digest as hmac_digest
import json
from pathlib import Path
from random import Random
import re
from shutil import copyfile
from tempfile import TemporaryDirectory

from data import digest


ARMS = ("control", "candidate")
AXES = ("horizontal", "vertical")
ORDER = ("a_before_b", "b_before_a", "ambiguous")
SCOPE = "sdxl-coco4000-spatial-blind-v1"
SAMPLING = {"resolution": [512, 512], "scheduler": "EulerDiscreteScheduler",
            "steps": 30, "guidance_scale": 7.5, "images_per_prompt": 1}
PAIRS = {
    "horizontal": (
        ("apple", "mug"), ("banana", "clock"), ("orange", "teddy bear"),
        ("bottle", "book"), ("vase", "scissors"), ("backpack", "bicycle"),
        ("umbrella", "suitcase"), ("skateboard", "sports ball"), ("keyboard", "spoon"),
        ("laptop", "banana"), ("toaster", "vase"), ("bowl", "baseball glove"),
        ("teddy bear", "bottle"), ("shoe", "apple"), ("hat", "mug"),
        ("camera", "orange"), ("toy robot", "book"), ("comb", "bottle"),
        ("pencil", "bowl"), ("telephone", "fork"), ("table lamp", "suitcase"),
        ("tennis racket", "backpack"), ("basketball", "umbrella"), ("guitar", "clock"),
        ("camera", "scarf"), ("toaster", "book"), ("banana", "hair dryer"),
        ("handbag", "watermelon"), ("sunglasses", "pear"), ("pineapple", "bicycle"),
        ("guitar", "skateboard"), ("shopping bag", "soccer ball"),
    ),
    "vertical": (
        ("apple", "fork"), ("banana", "mug"), ("orange", "scissors"),
        ("bottle", "clock"), ("vase", "book"), ("backpack", "shoe"),
        ("umbrella", "tennis racket"), ("skateboard", "hat"), ("keyboard", "bowl"),
        ("laptop", "apple"), ("toaster", "bottle"), ("bowl", "teddy bear"),
        ("teddy bear", "clock"), ("shoe", "spoon"), ("hat", "fork"),
        ("camera", "pear"), ("toy robot", "mug"), ("comb", "scissors"),
        ("pencil", "clock"), ("telephone", "bottle"), ("table lamp", "handbag"),
        ("tennis racket", "soccer ball"), ("basketball", "book"), ("guitar", "backpack"),
        ("camera", "sunglasses"), ("toaster", "scarf"), ("banana", "sunglasses"),
        ("handbag", "orange"), ("sunglasses", "pineapple"), ("pineapple", "spoon"),
        ("guitar", "umbrella"), ("shopping bag", "mug"),
    ),
}


def read(path):
    return json.loads(path.read_bytes())


def create(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def indefinite(name):
    return ("an " if name[0] in "aeiou" else "a ") + name


def freeze():
    groups = []
    for axis in AXES:
        relation = "to the left of" if axis == "horizontal" else "above"
        for n, labels in enumerate(PAIRS[axis], 1):
            group = f"{axis[0]}{n:02d}"
            seed = int.from_bytes(sha256(f"{SCOPE}:{group}".encode()).digest()[:4], "big") & 0x7fffffff
            prompts = []
            for i, (first, second) in enumerate((labels, labels[::-1]), 1):
                direction = ("Flat lay studio photograph of two objects on a plain background. "
                             f"Place {indefinite(first)} {relation} {indefinite(second)}. "
                             "Both objects are fully visible.")
                prompts.append({"id": f"{group}-{i}", "seed": seed, "prompt": direction,
                                "expected_order": ORDER[i-1]})
            groups.append({"group": group, "axis": axis, "labels": list(labels), "seed": seed,
                           "prompts": prompts})
    if (Counter(g["axis"] for g in groups) != dict.fromkeys(AXES, 32)
            or len({frozenset(g["labels"]) for g in groups}) != 64
            or len({g["seed"] for g in groups}) != 64):
        raise ValueError("Spatial roster requires distinct groups, seeds and 32 groups per axis")
    return {"schema": 1, "scope": SCOPE, "arms": list(ARMS), "sampling": SAMPLING,
            "design": "Hand-authored holdout prompts. No training photos or labels are used. Swap spatial order with shared seed.",
            "groups": groups}


def checked_plan(path, expected):
    plan = read(path)
    if digest(path) != expected or plan != freeze():
        raise ValueError("Frozen spatial prompt plan differs")
    return plan


def checked_images(plan, pin, receipt, image_dir):
    ids = {p["id"] for g in plan["groups"] for p in g["prompts"]}
    if receipt.get("schema") != 1 or receipt.get("plan_sha256") != pin:
        raise ValueError("Render receipt differs from the frozen plan")
    verified = {}
    root = image_dir.resolve(strict=True)
    for row in receipt["rows"]:
        key = row["arm"], row["prompt_id"]
        if key[0] not in ARMS or key[1] not in ids or key in verified:
            raise ValueError("Unexpected or duplicate render slot")
        if row["status"] == "failed":
            if "image" in row or "sha256" in row:
                raise ValueError("Failed slot must not claim an image")
            verified[key] = None
            continue
        if row["status"] != "ok":
            raise ValueError("Render status must be ok or failed")
        name = row["image"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+\.png", name):
            raise ValueError("Only flat PNG render names are accepted")
        path = root / name
        if path.is_symlink() or digest(path) != row["sha256"]:
            raise ValueError("Render PNG bytes differ from receipt")
        with path.open("rb") as stream:
            if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError("Render artifact is not a PNG")
        verified[key] = path, row["sha256"]
    return verified


def reviewer_order(group, prompt):
    expected = prompt["expected_order"]
    return ORDER[1 - ORDER.index(expected)] if sorted(group["labels"]) != group["labels"] else expected


def review(plan, pin, receipt, image_dir, nonce, output):
    if output.exists() or len(nonce) < 32:
        raise ValueError("Require a new private review directory and at least 32 nonce bytes")
    images = checked_images(plan, pin, receipt, image_dir)
    absent, public, private = [], [], []
    with TemporaryDirectory(dir=output.parent, prefix=".spatial-review-") as folder:
        stage = Path(folder) / "review"
        stage.mkdir(mode=0o700)
        review_dir = stage / "reviewer"
        review_dir.mkdir()
        for group in plan["groups"]:
            # Alphabetical labels do not reveal the intended orientation of either variant.
            labels = sorted(group["labels"])
            for prompt in group["prompts"]:
                for arm in ARMS:
                    key = arm, prompt["id"]
                    image = images.get(key)
                    if image is None:
                        absent.append({"arm": arm, "prompt_id": prompt["id"],
                                       "status": "failed" if key in images else "missing"})
                        continue
                    token = hmac_digest(nonce, "\x00".join(key).encode(), "sha256").hex()[:24]
                    name = token + ".png"
                    path, image_sha = image
                    copyfile(path, review_dir / name)
                    if digest(review_dir / name) != image_sha:
                        raise ValueError("Review copy differs from the checked render")
                    public.append({"id": token, "image": name, "sha256": image_sha,
                                   "labels": labels, "axis": group["axis"]})
                    private.append({"id": token, "arm": arm, "prompt_id": prompt["id"],
                                    "expected_order": reviewer_order(group, prompt)})
        create(review_dir / "review.json", {
            "schema": 1,
            "rubric": ("Mark label_a_present and label_b_present independently using the two displayed names. "
                       "For horizontal, a_before_b means A is left of B by visible centers. "
                       "For vertical, it means A is above B. Use ambiguous when the order is not clear "
                       "or either object is absent, unidentified, or duplicated."),
            "order_choices": list(ORDER),
            "slots": sorted(public, key=lambda row: row["id"]),
        })
        review_sha = digest(review_dir / "review.json")
        create(stage / "private-key.json", {"schema": 1, "plan_sha256": pin,
                                          "review_sha256": review_sha, "missing": absent, "slots": private})
        stage.rename(output)
    return {"review_sha256": review_sha, "review_slots": len(public), "planned_render_slots": 256,
            "unavailable": len(absent), "private_key_sha256": digest(output / "private-key.json")}


def ratings(doc, review_sha, ids):
    if (doc.get("schema") != 1 or doc.get("review_sha256") != review_sha
            or not isinstance(doc.get("reviewer"), str) or not doc["reviewer"].strip()):
        raise ValueError("Review annotations must name a reviewer and pin their blind roster")
    result = {}
    for row in doc["ratings"]:
        ident = row["id"]
        if (ident not in ids or ident in result or row["observed_order"] not in ORDER
                or type(row["label_a_present"]) is not bool or type(row["label_b_present"]) is not bool):
            raise ValueError("Invalid or duplicate reviewer rating")
        present = row["label_a_present"] and row["label_b_present"]
        if not present and row["observed_order"] != "ambiguous":
            raise ValueError("A missing object cannot have an observed order")
        result[ident] = present, row["observed_order"]
    return result


def paired_ci(groups):
    by_axis = [[row for row in groups if row["axis"] == axis] for axis in AXES]
    rng = Random(20261203)
    draws = []
    for _ in range(10000):
        sample = [rng.choice(rows) for rows in by_axis for _ in rows]
        draws.append(sum(row["density_delta"] for row in sample) / len(sample))
    bounds = sorted(draws)
    return [bounds[249], bounds[9749]]


def score(plan, pin, key, key_sha, votes):
    if key.get("schema") != 1 or key.get("plan_sha256") != pin or len(votes) != 2:
        raise ValueError("Expected frozen plan and two independent reviews")
    groups = {p["id"]: (g, p) for g in plan["groups"] for p in g["prompts"]}
    planned = {(arm, prompt_id) for arm in ARMS for prompt_id in groups}
    mapping = {(r["arm"], r["prompt_id"]): r for r in key["slots"] + key["missing"]}
    tokens = {row["id"] for row in key["slots"]}
    if (set(mapping) != planned or len(mapping) != len(key["slots"]) + len(key["missing"])
            or len(tokens) != len(key["slots"])
            or any(row["status"] not in {"failed", "missing"} for row in key["missing"])
            or any(row["expected_order"] != reviewer_order(*groups[row["prompt_id"]])
                   for row in key["slots"])):
        raise ValueError("Private review key does not cover the original roster exactly")
    if len({doc["reviewer"].strip().casefold() for doc in votes}) != 2:
        raise ValueError("Expected two distinct reviewers")
    reviews = [ratings(doc, key["review_sha256"], tokens) for doc in votes]
    group_differences = Counter()
    rows = []
    for (arm, prompt_id), slot in sorted(mapping.items()):
        group, _ = groups[prompt_id]
        ident = slot.get("id")
        a, b = (review.get(ident) for review in reviews)
        status = slot.get("status")
        both_present = joint = False
        if status is None:
            if a is None or b is None:
                status = "unrated"
            else:
                status = "rated" if a == b else "disagreed"
                both_present = a[0] and b[0]
                joint = both_present and a[1] == b[1] == slot["expected_order"]
        rows.append({"arm": arm, "prompt_id": prompt_id, "group": group["group"], "axis": group["axis"],
                     "status": status, "both_present": both_present, "joint_success": joint})
        if joint:
            group_differences[group["group"]] += 1 if arm == "candidate" else -1
    group_effects = [{"axis": g["axis"], "density_delta": group_differences[g["group"]] / 2}
                     for g in plan["groups"]]
    arm_results = {}
    for arm in ARMS:
        axes = {}
        for axis in AXES:
            subset = [row for row in rows if row["arm"] == arm and row["axis"] == axis]
            axes[axis] = {"planned": len(subset), "both_present": sum(row["both_present"] for row in subset),
                          "joint_success": sum(row["joint_success"] for row in subset),
                          "status_counts": dict(Counter(row["status"] for row in subset))}
        arm_results[arm] = axes
    delta = sum(r["density_delta"] for r in group_effects) / len(group_effects)
    interval = paired_ci(group_effects)
    complete = all(r["status"] != "unrated" for r in rows)
    return {"schema": 1, "plan_sha256": pin, "private_key_sha256": key_sha, "review_complete": complete,
            "planned_per_arm": 128, "paired_group_count": 64,
            "arms": arm_results, "joint_success_delta": delta, "paired_group_ci95": interval,
            "spatial_gate_passed": complete and delta >= .05 and interval[0] > 0,
            "general_clip_verified": False, "rows": rows}


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    frozen = commands.add_parser("freeze")
    frozen.add_argument("output", type=Path)
    make = commands.add_parser("prepare-review")
    measure = commands.add_parser("score")
    for command in (make, measure):
        command.add_argument("plan", type=Path)
        command.add_argument("plan_sha256")
        command.add_argument("output", type=Path)
    for field in ("receipt", "images", "nonce_file"):
        make.add_argument(field, type=Path)
    for field in ("private_key", "review_a", "review_b"):
        measure.add_argument(field, type=Path)
    measure.add_argument("--private-key-sha256", required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        create(args.output, freeze())
        print(digest(args.output))
        return
    plan = checked_plan(args.plan, args.plan_sha256)
    if args.command == "prepare-review":
        print(json.dumps(review(plan, args.plan_sha256, read(args.receipt), args.images,
                                args.nonce_file.read_bytes(), args.output), sort_keys=True))
        return
    if digest(args.private_key) != args.private_key_sha256:
        raise ValueError("Private key SHA changed")
    result = score(plan, args.plan_sha256, read(args.private_key), args.private_key_sha256,
                   [read(args.review_a), read(args.review_b)])
    create(args.output, result)


if __name__ == "__main__":
    main()
