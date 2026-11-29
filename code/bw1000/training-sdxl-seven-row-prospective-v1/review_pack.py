"""Prepare separately randomized, arm-blind reviews inside the cluster."""

import json
from secrets import SystemRandom, token_hex

from plan import digest, frozen, need, put, read, wire
from renderer import render
from score_cpu import final_pairs


CRITERIA = {
    "single_complete_target_object": "Does the image show a single, complete, recognizable product matching the prompt?",
    "plain_clean_background": "Is the background plain and clean, with no distracting props, text, or visible artifacts?",
}


def prepare(output, generation, plan_path, terminal_path, terminal_sha):
    plan, plan_sha = frozen(plan_path)
    terminal = json.loads(read(terminal_path, 48 << 10, terminal_sha))
    _, pairs = final_pairs(generation, plan, plan_sha, terminal)
    need(len(pairs) == plan["planned_pairs"], "All pairs required to assemble the blind screen")
    slots = [(item, image) for item, left, right in pairs for image in (left, right)]
    images = {}
    for item, row in slots:
        key = (row["arm"], row["pair"])
        name = f"{key[0]}-{key[1]:02d}.private.png"
        need(row["image"] == name, "Wrong native review PNG name")
        raw = read(generation / name, 2 << 20, row["image_SHA256"])
        need(len(raw) == row["image_bytes"], "Wrong native review PNG extent")
        images[key] = raw
    rng = SystemRandom()
    output.mkdir(mode=0o700)
    private = output / "arm-key"
    private.mkdir(mode=0o700)
    receipts = {}
    for reviewer in ("reviewer-a", "reviewer-b"):
        folder = output / reviewer
        folder.mkdir(mode=0o700)
        order = list(slots)
        rng.shuffle(order)
        keys = {}
        queue_rows = []
        for item, row in order:
            ident = token_hex(12)
            key = (row["arm"], row["pair"])
            need(ident not in keys, "Repeated anonymous ID")
            name = ident + ".png"
            put(folder / name, images[key])
            keys[ident] = dict(arm=key[0], pair=key[1], SHA256=row["image_SHA256"])
            queue_rows.append(dict(id=ident, image=name, prompt=item["prompt"], SHA256=row["image_SHA256"]))
        queue = wire(dict(criteria=CRITERIA, slots=queue_rows))
        queue_sha = digest(queue)
        put(folder / "queue.json", queue)
        html = render(folder, queue_sha)
        put(folder / "review.html", html)
        key_data = wire(dict(queue_SHA256=queue_sha, plan_SHA256=plan_sha, slots=keys))
        put(private / (reviewer + ".json"), key_data)
        receipts[reviewer] = dict(queue_SHA256=queue_sha, html_SHA256=digest(html),
                                 mapping_SHA256=digest(key_data), images=len(queue_rows))
    return dict(plan_SHA256=plan_sha, generation_result_SHA256=terminal["worker_result_SHA256"],
                planned_ratings=2 * plan["planned_slots"], reviewers=receipts,
                ratings_collected=0, images_transferred=0)


def review_outcome(raw_ratings, key, plan):
    raw = json.loads(raw_ratings)
    need(raw["queue_SHA256"] == key["queue_SHA256"] and isinstance(raw["reviewer_id"], str)
         and bool(raw["reviewer_id"].strip()), "Reviewer receipt differs")
    rows = raw["ratings"]
    found = {}
    for row in rows:
        ident = row["id"]
        need(ident in key["slots"] and ident not in found and set(row) == {"id", *CRITERIA}
             and all(type(row[field]) is bool for field in CRITERIA), "Malformed or duplicated rubric response")
        found[ident] = all(row[field] for field in CRITERIA)
    pairs = {(v["arm"], v["pair"]): found.get(ident, False) for ident, v in key["slots"].items()}
    need(len(pairs) == plan["planned_slots"], "Incomplete private map")
    return raw["reviewer_id"].strip(), pairs, plan["planned_slots"] - len(found)


def decision(a, b, plan):
    need(a[0] != b[0], "Two reviewers must use distinct reviewer IDs")
    passes = {arm: sum(a[1][arm, i] and b[1][arm, i] for i in range(plan["planned_pairs"]))
              for arm in plan["arms"]}
    delta = passes["cp25"] - passes["base"]
    return dict(passes=passes, net_gain=delta, planned_pairs=plan["planned_pairs"],
                unresolved_ratings=a[2]+b[2], screen_pass=delta >= 2)
