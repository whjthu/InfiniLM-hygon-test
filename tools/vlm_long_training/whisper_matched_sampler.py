"""Read both native matched-dose samplers without touching blind references."""

from collections import Counter, defaultdict
import json
import math

from audio_release_preflight import pinned, rows, under


ARMS = ("release6k", "release20k")
EXPOSURES = 20000
BATCH = 16
UPDATES = EXPOSURES // BATCH
UNIQUE = {"release6k": 6000, "release20k": 20000}
LIMITS = {"frames": 0.0025, "lexical_tokens": 0.01}


def document(path):
    return json.loads(path.read_bytes())


def release(project, spec):
    root = under(project, spec["path"])
    doc = document(pinned(root / "receipt.json", spec["sha256"]))
    return root, doc


def member(root, receipt, name):
    return pinned(under(root, root / name), receipt["outputs"][name]["sha256"])


def read_arm(path, arm, spec, expected_report):
    ordered = list(rows(path))
    counts, lexical, frames, groups = Counter(), 0, 0, set()
    repeats = defaultdict(set)
    entries = {}
    for row in ordered:
        if set(row) != {"id", "frames", "lexical_tokens", "pcm_sha256", "speaker_group", "repeat"}:
            raise ValueError("Unexpected matched-dose sampler row")
        key = row["id"]
        if (not isinstance(key, str) or not key or not row["speaker_group"] or
                not isinstance(row["pcm_sha256"], str) or len(row["pcm_sha256"]) != 64 or
                any(type(row[name]) is not int for name in ("frames", "lexical_tokens", "repeat")) or
                not 0 < row["frames"] <= spec["maximum_frames"] or not 0 < row["lexical_tokens"] <= 447 or
                row["repeat"] < 0 or row["repeat"] in repeats[key]):
            raise ValueError("Invalid or repeated sampler occurrence")
        repeats[key].add(row["repeat"])
        fixed = (row["frames"], row["lexical_tokens"], row["pcm_sha256"], row["speaker_group"])
        if entries.setdefault(key, fixed) != fixed:
            raise ValueError("Repeated input has inconsistent source metadata")
        counts[key] += 1
        lexical += row["lexical_tokens"]
        frames += row["frames"]
        groups.add(row["speaker_group"])
    if len(ordered) != EXPOSURES or len(counts) != UNIQUE[arm] or any(
        max(repeats[key]) + 1 != n for key, n in counts.items()
    ):
        raise ValueError("Sampler coverage or repeat ordinal sequence changed")
    report = {"exposures": len(ordered), "unique": len(counts), "speakers": len(groups),
              "frames": frames, "lexical_tokens": lexical,
              "min_exposures_per_example": min(counts.values()), "max_exposures_per_example": max(counts.values())}
    cap = (3, 4) if arm == "release6k" else (1, 1)
    if report != expected_report or (
        report["min_exposures_per_example"], report["max_exposures_per_example"]
    ) != cap:
        raise ValueError("Recomputed dosage or fixed exposure-per-example limits differ")
    return ordered, entries, report


def read_pair(project, spec, receipt_pin):
    root = under(project, spec["dose_root"])
    receipt = document(pinned(root / "dose-receipt.json", receipt_pin))
    if (receipt.get("feasible") is not True or receipt.get("plan_sha256") != spec["dose_plan_sha256"] or
            receipt.get("blind_files_read") is not False or receipt.get("gpu_updates") != 0 or
            set(receipt["sampler_sha256"]) != set(ARMS)):
        raise ValueError("Missing feasible, supervised-only r2 matched-dose receipt")
    samplers = {}
    for arm in ARMS:
        path = pinned(root / f"{arm}.jsonl", receipt["sampler_sha256"][arm])
        samplers[arm] = read_arm(path, arm, spec, receipt["arms"][arm])
    small, large = (samplers[arm] for arm in ARMS)
    if not small[1].keys() <= large[1].keys() or any(small[1][key] != large[1][key] for key in small[1]):
        raise ValueError("The original 6k inputs must be identical members of the 20k sampler")
    for name, limit in LIMITS.items():
        actual = abs(small[2][name] - large[2][name]) / large[2][name]
        if actual > limit or not math.isclose(actual, receipt["relative_mismatch"][name], rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError("The two sampler doses do not close to the approved limits")
    holdouts = []
    for arm in ARMS:
        folder, release_receipt = release(project, spec["releases"][arm])
        if release_receipt["counts"]["train"]["rows"] != UNIQUE[arm] or release_receipt["counts"]["test"][
            "rows"
        ] != 512 or release_receipt["counts"]["test"]["groups"] != 9:
            raise ValueError("The release does not carry the approved train and held-out sizes")
        holdouts.append({key: release_receipt["outputs"][key]["sha256"]
                         for key in ("dev.jsonl", "test.jsonl", "gold.private.jsonl")})
    if holdouts[0] != holdouts[1] or holdouts[0] != spec["holdouts"]:
        raise ValueError("The two matched arms must share the frozen development and blind set")
    return receipt, samplers


def read_training(project, spec, arm, entries):
    folder, receipt = release(project, spec["releases"][arm])
    assets, labels = {}, {}
    groups, pcm = {}, {}
    for row in rows(member(folder, receipt, "assets.jsonl")):
        if groups.setdefault(row["speaker_group"], row["split"]) != row["split"] or pcm.setdefault(
            row["pcm_sha256"], row["split"]
        ) != row["split"]:
            raise ValueError("Speaker or exact audio leaked across the training split")
        if row["split"] != "train":
            continue
        if row["id"] in assets:
            raise ValueError("Duplicate supervised asset identity")
        assets[row["id"]] = row
    for row in rows(member(folder, receipt, "train.jsonl")):
        key = row["id"]
        if key in labels or key not in assets or row["audios"] != [assets[key]["audio"]] or [
            message["role"] for message in row["messages"]
        ] != ["user", "assistant"]:
            raise ValueError("Training inputs do not join the exact supervised release")
        labels[key] = row
    if not assets.keys() == labels.keys() == entries.keys():
        raise ValueError("Published sampler must cover every underlying training example")
    for key, (frames, _, fingerprint, speaker) in entries.items():
        asset = assets[key]
        if (asset["frames"], asset["pcm_sha256"], asset["speaker_group"], asset["sample_rate"]) != (
            frames, fingerprint, speaker, 16000
        ):
            raise ValueError("Actual train manifest differs from the matched-dose row")
    return assets, labels


def positions(step, rank):
    if not 0 <= step < UPDATES or not 0 <= rank < 8:
        raise ValueError("Cursor is outside the planned eight-rank workload")
    return step * BATCH + rank, step * BATCH + 8 + rank
