"""Freeze a matched Whisper exposure plan without reading development or blind data."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from audio_release_preflight import pinned, rows, under


def train_metadata(project, entry, tokenizer):
    release = under(project, entry["path"])
    receipt = json.loads(pinned(release / "receipt.json", entry["sha256"]).read_bytes())
    pins = receipt["outputs"]
    evidence = {}
    for asset in rows(pinned(release / "assets.jsonl", pins["assets.jsonl"]["sha256"])):
        if asset["split"] != "train":
            continue
        key = asset["id"]
        if key in evidence or asset["sample_rate"] != 16000 or not 0 < asset["frames"]:
            raise ValueError("Duplicate utterance or incompatible real waveform metadata")
        evidence[key] = asset
    manifest = list(rows(pinned(release / "train.jsonl", pins["train.jsonl"]["sha256"])))
    if ({row["id"] for row in manifest} != evidence.keys() or len(manifest) != len(evidence)
            or len(manifest) != receipt["counts"]["train"]["rows"]):
        raise ValueError("Supervised release and audio metadata do not join exactly")
    items = {}
    for offset in range(0, len(manifest), 256):
        batch = manifest[offset:offset + 256]
        references = []
        for row in batch:
            asset = evidence[row["id"]]
            if row["audios"] != [asset["audio"]] or [m["role"] for m in row["messages"]] != ["user", "assistant"]:
                raise ValueError("Wrong sources or supervision used in ASR dose calculation")
            references.append(row["messages"][1]["content"])
        ids = tokenizer(references, add_special_tokens=False, truncation=False)["input_ids"]
        for row, tokens in zip(batch, ids, strict=True):
            asset = evidence[row["id"]]
            if not tokens or len(tokens) > 447:
                raise ValueError("A supervised transcript falls outside the bounded decoder input")
            items[row["id"]] = dict(id=row["id"], frames=asset["frames"], lexical_tokens=len(tokens),
                                     pcm_sha256=asset["pcm_sha256"], speaker_group=asset["speaker_group"])
    return items


def repeat_counts(small, big, integer_repeat_count, tolerance):
    import numpy as np

    features = ("frames", "lexical_tokens")
    vector = lambda rows: np.array([[r[name] for name in features] for r in rows], dtype=np.float64)
    a, b = vector(small), vector(big)
    offset, scale = a.mean(axis=0), a.std(axis=0)
    if not np.all(scale > 0) or integer_repeat_count <= 0:
        raise ValueError("Matched-dose planning requires a varied smaller cohort and positive repeats")
    standardized = (a - offset) / scale
    target = ((b.sum(axis=0) - a.sum(axis=0)) / integer_repeat_count - offset) / scale
    coefficient = np.zeros(2)
    for _ in range(40):
        logp = standardized @ coefficient
        p = np.exp(logp - np.max(logp))
        p /= p.sum()
        mean = p @ standardized
        error = target - mean
        if float(np.linalg.norm(error)) < 1e-8:
            break
        centered = standardized - mean
        covariance = (centered * p[:, None]).T @ centered
        delta = np.linalg.solve(covariance, error)
        coefficient += delta / max(1, float(np.linalg.norm(delta)))
    else:
        raise ValueError("Cannot construct the requested matched frame and token dose")
    fractional = p * integer_repeat_count
    repeats = np.floor(fractional).astype(np.int64)
    remainder = integer_repeat_count - int(repeats.sum())
    indices = sorted(range(len(small)), key=lambda i: (-(fractional[i] - repeats[i]), small[i]["id"]))[:remainder]
    repeats[indices] += 1
    # Repair the integer rounding while retaining every utterance and the fixed exposure count.
    totals = b.sum(axis=0)
    dose_scale = totals * np.array([tolerance[name] for name in features])
    units = a / dose_scale
    residual = (a.sum(axis=0) + repeats @ a - totals) / dose_scale
    for _ in range(64):
        if np.max(np.abs(residual)) <= 1:
            break
        projection = units @ residual
        donors = np.flatnonzero(repeats > 0)
        donors = donors[np.argsort(-projection[donors], kind="stable")[:64]]
        changes = residual + units[None, :, :] - units[donors, None, :]
        scores = np.linalg.norm(changes, axis=-1)
        scores[np.arange(len(donors)), donors] = np.inf
        donor_index, recipient = np.unravel_index(scores.argmin(), scores.shape)
        if scores[donor_index, recipient] >= np.linalg.norm(residual):
            break
        repeats[donors[donor_index]] -= 1
        repeats[recipient] += 1
        residual = changes[donor_index, recipient]
    if int(repeats.sum()) != integer_repeat_count:
        raise ValueError("Repeat allocation does not close to the same optimizer workload")
    return repeats.tolist()


def pin_plan(spec, left, right):
    if len(left) != spec["small_rows"] or len(right) != spec["large_rows"] or not left.keys() <= right.keys():
        raise ValueError("Expected the exact nested 6k and 20k supervised cohorts")
    if any(left[key] != right[key] for key in left):
        raise ValueError("A shared speech sample differs between the nested releases")
    a = [left[key] for key in sorted(left)]
    b = [right[key] for key in sorted(right)]
    too_long = [sum(row["frames"] > spec["maximum_frames"] for row in arm) for arm in (a, b)]
    if any(too_long):
        return None, {"feasible": False, "cause": "requires a new shared maximum-duration scope", "over_cap": too_long}
    repetitions = repeat_counts(a, b, len(b)-len(a), spec["tolerance"])
    initial = [(row, repeat) for row, count in zip(a, repetitions, strict=True) for repeat in range(count + 1)]
    expanded = [(row, 0) for row in b]

    def shuffled(arm):
        def value(item):
            row, repeat = item
            return sha256(f"{spec['seed']}:{row['id']}:{repeat}".encode()).digest()
        return [{**row, "repeat": repeat} for row, repeat in sorted(arm, key=value)]

    arms = {"release6k": shuffled(initial), "release20k": shuffled(expanded)}
    totals = {name: {k: sum(r[k] for r in items) for k in ("frames", "lexical_tokens")} for name, items in arms.items()}
    delta = {k: abs(totals["release6k"][k] - v) / v for k, v in totals["release20k"].items()}
    feasible = all(delta[k] <= spec["tolerance"][k] for k in delta)
    summaries = {}
    for name, arm in arms.items():
        counts = Counter(row["id"] for row in arm)
        summaries[name] = dict(exposures=len(arm), unique=len(counts), speakers=len({r["speaker_group"] for r in arm}),
                               min_exposures_per_example=min(counts.values()), max_exposures_per_example=max(counts.values()),
                               **totals[name])
    return arms if feasible else None, {"feasible": feasible, "relative_mismatch": delta, "arms": summaries}


def main():
    from transformers import WhisperTokenizerFast

    parser = ArgumentParser(description=__doc__)
    for key in ("project", "plan", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    pin = args.plan_sha256
    spec = json.loads(pinned(under(project, args.plan), pin).read_bytes())
    model = Path(spec["model"])
    for name, digest in spec["tokenizer_files"].items():
        pinned(model / name, digest)
    tokenizer = WhisperTokenizerFast.from_pretrained(model, local_files_only=True)
    a, b = (train_metadata(project, entry, tokenizer) for entry in spec["releases"])
    arms, report = pin_plan(spec, a, b)
    out = under(project, args.output)
    report.update(plan_sha256=pin, blind_files_read=False, gpu_updates=0)
    if arms is not None:
        report["sampler_sha256"] = {}
        for key, items in arms.items():
            data = b"".join(json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n" for row in items)
            with (out / (key + ".jsonl")).open("xb") as file:
                file.write(data)
            report["sampler_sha256"][key] = sha256(data).hexdigest()
    with (out / "dose-receipt.json").open("x", encoding="utf-8") as receipt:
        json.dump(report, receipt, ensure_ascii=False, allow_nan=False)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
