"""Score independent LibriSpeech predictions with fixed denominators and paired speaker bootstrap."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
import re
import unicodedata

from audio_release_preflight import pinned, rows, under


FAILURES = {"failed", "timeout", "cap", "cancelled", "rejected", "missing"}
BOOTSTRAP_SEED = 20261203


def tokens(value):
    if not isinstance(value, str):
        raise ValueError("Transcript must be text")
    text = unicodedata.normalize("NFKC", value).casefold().replace("’", "'")
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)


def edits(reference, hypothesis):
    # Each cell carries (total, substitutions, deletions, insertions).
    previous = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, expected in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, actual in enumerate(hypothesis, 1):
            diagonal = previous[j - 1]
            if expected == actual:
                current.append(diagonal)
                continue
            t, s, d, n = diagonal
            substitution = (t + 1, s + 1, d, n)
            t, s, d, n = previous[j]
            deletion = (t + 1, s, d + 1, n)
            t, s, d, n = current[-1]
            insertion = (t + 1, s, d, n + 1)
            current.append(min((substitution, deletion, insertion), key=lambda cost: cost[0]))
        previous = current
    return previous[-1][1:]


def by_id(records):
    result = {}
    for row in records:
        key = row["id"]
        if not isinstance(key, str) or not key or key in result:
            raise ValueError("Invalid or repeated utterance ID")
        result[key] = row
    return result


def load_reference(project, release, pin, expected_rows, expected_speakers):
    receipt = json.loads(pinned(release / "receipt.json", pin).read_bytes())
    outputs = receipt["outputs"]
    if receipt["counts"]["test"]["rows"] != expected_rows or receipt["counts"]["test"]["groups"] != expected_speakers:
        raise ValueError("Frozen denominator differs from the planned evaluation")
    read = lambda name: rows(pinned(under(project, release / name), outputs[name]["sha256"]))
    plan = by_id(read("test.jsonl"))
    reference = by_id(read("gold.private.jsonl"))
    metadata = by_id(row for row in read("assets.jsonl") if row["split"] == "test")
    if not plan.keys() == reference.keys() == metadata.keys() or len(plan) != expected_rows:
        raise ValueError("Frozen input, reference and audio evidence do not align")
    episodes = {}
    for key, label in reference.items():
        asset = metadata[key]
        if plan[key]["audios"] != [asset["audio"]] or [msg["role"] for msg in plan[key]["messages"]] != ["user"]:
            raise ValueError("Evaluation plan includes the wrong audio or a reference-bearing role")
        words = tokens(label["transcript"])
        if not words or not asset["speaker_group"]:
            raise ValueError("Evaluation reference or source group is empty")
        episodes[key] = (words, asset["speaker_group"], asset["pcm_sha256"])
    if len({speaker for _, speaker, _ in episodes.values()}) != expected_speakers:
        raise ValueError("Actual speaker count differs from the plan")
    return episodes


def accumulate(data, errors, denominators, key):
    for prefix, vector, n in zip(("word", "char"), errors, denominators):
        data[key][prefix + "_reference"] += n
        for loss, value in zip(("substitutions", "deletions", "insertions"), vector):
            data[key][prefix + "_" + loss] += value


def rates(counts):
    result = {}
    for prefix, rate in (("word", "wer"), ("char", "cer")):
        denom = counts[prefix + "_reference"]
        error = sum(counts[prefix + "_" + label] for label in ("substitutions", "deletions", "insertions"))
        result[rate] = error / denom
    return result


def arm(reference, predicted):
    if set(predicted) - set(reference):
        raise ValueError("Prediction contains unplanned utterances")
    groups, dispositions = defaultdict(Counter), Counter()
    for key, (expected, speaker, pcm) in reference.items():
        row = predicted.get(key)
        status, actual = "missing", []
        if row is not None:
            status = row["status"]
            if row["pcm_sha256"] != pcm or status not in FAILURES | {"ok"}:
                raise ValueError("Recorded input PCM or prediction disposition differs")
            if status == "ok":
                actual = tokens(row["text"])
                if not actual:
                    status = "empty"
        dispositions[status] += 1
        a, b = "".join(expected), "".join(actual)
        accumulate(groups, (edits(expected, actual), edits(a, b)), (len(expected), len(a)), speaker)
    total = sum(groups.values(), Counter())
    return groups, {"planned": len(reference), "failures": len(reference) - dispositions["ok"],
                    "dispositions": dict(dispositions), **dict(total), **rates(total)}


def paired(base, candidate, bootstrap):
    speakers = sorted(base)
    if set(speakers) != set(candidate):
        raise ValueError("Paired arms must have the same held-out speaker groups")
    rng = Random(BOOTSTRAP_SEED)
    delta = {"wer": [], "cer": []}
    for _ in range(bootstrap):
        picks = rng.choices(speakers, k=len(speakers))
        x = rates(sum((base[key] for key in picks), Counter()))
        y = rates(sum((candidate[key] for key in picks), Counter()))
        for name in delta:
            delta[name].append(y[name] - x[name])
    observed0 = rates(sum(base.values(), Counter()))
    observed1 = rates(sum(candidate.values(), Counter()))
    report = {}
    for name, values in delta.items():
        values.sort()
        report[name] = {"candidate_minus_baseline": observed1[name] - observed0[name],
                        "bootstrap_ci95": [values[int(bootstrap * 0.025)], values[int(bootstrap * 0.975) - 1]]}
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--expected-rows", type=int, default=512)
    parser.add_argument("--expected-speakers", type=int, default=9)
    parser.add_argument("--arm", action="append", nargs=3, metavar=("NAME", "PREDICTIONS", "SHA256"), required=True)
    parser.add_argument("--compare", action="append", nargs=2, metavar=("BASELINE", "CANDIDATE"), required=True)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    ref = load_reference(project, under(project, args.release), args.release_sha256,
                         args.expected_rows, args.expected_speakers)
    scores = {}
    for name, path, digest in args.arm:
        if name in scores:
            parser.error("Duplicate prediction arm")
        scores[name] = arm(ref, by_id(rows(pinned(under(project, path), digest))))
    pairs = [{"baseline": a, "candidate": b, "delta": paired(scores[a][0], scores[b][0], 2000)}
             for a, b in args.compare]
    print(json.dumps({"speaker_groups": args.expected_speakers, "planned_utterances": len(ref),
                      "normalizer": "nfkc-casefold-apostrophe-v1", "normalizer_unicode_version": unicodedata.unidata_version,
                      "arms": {name: data[1] for name, data in scores.items()}, "paired": pairs}, allow_nan=False))


if __name__ == "__main__":
    main()
