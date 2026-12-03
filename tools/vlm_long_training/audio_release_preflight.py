"""Verify frozen ASR or audio-event releases and decode a bounded PCM sample."""

from argparse import ArgumentParser
from array import array
from collections import Counter
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import wave


SPLITS = ("train", "dev", "test")
GROUP_FIELDS = {"asr": "speaker_group", "events": "uploader_group"}
MEDIA_LIMIT = 24


def checksum(path):
    result = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def under(project, value):
    path = (project / value).resolve(strict=True)
    if not path.is_relative_to(project) or path == project:
        raise ValueError("Frozen audio path is outside the shared project")
    return path


def digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Expected a complete SHA-256")
    return value


def pinned(path, pin):
    if checksum(path) != digest(pin):
        raise ValueError(f"SHA-256 differs for {path.name}")
    return path


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def check_geometry(frames, rate, item):
    if frames != item["frames"] or rate != item["sample_rate"] or not 0 < frames <= rate * 60:
        raise ValueError("Decoded audio geometry differs from bounded receipt metadata")


def read_wave(path, item):
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getcomptype()) != (1, 2, "NONE"):
            raise ValueError("Frozen decoder contract requires mono PCM 16-bit WAV")
        frames, rate = audio.getnframes(), audio.getframerate()
        check_geometry(frames, rate, item)
        return frames, rate, audio.readframes(frames), "stdlib-wave"


def read_flac(path, item):
    class SndInfo(ctypes.Structure):
        _fields_ = [("frames", ctypes.c_int64), ("samplerate", ctypes.c_int),
                    ("channels", ctypes.c_int), ("format", ctypes.c_int),
                    ("sections", ctypes.c_int), ("seekable", ctypes.c_int)]

    lib = ctypes.CDLL("libsndfile.so.1")
    lib.sf_open.argtypes = (ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(SndInfo))
    lib.sf_open.restype = ctypes.c_void_p
    lib.sf_readf_short.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_short), ctypes.c_int64)
    lib.sf_readf_short.restype = ctypes.c_int64
    lib.sf_close.argtypes = (ctypes.c_void_p,)
    lib.sf_close.restype = ctypes.c_int
    info = SndInfo()
    handle = lib.sf_open(os.fsencode(path), 0x10, ctypes.byref(info))
    if not handle:
        raise ValueError("libsndfile could not open this pinned FLAC")
    try:
        if info.channels != 1 or info.format & 0x0FFFFFFF != 0x170002:
            raise ValueError("Frozen decoder contract requires mono PCM 16-bit FLAC")
        frames, rate = info.frames, info.samplerate
        check_geometry(frames, rate, item)
        buf = (ctypes.c_short * frames)()
        if lib.sf_readf_short(handle, buf, frames) != frames:
            raise ValueError("libsndfile did not decode all declared frames")
        pcm = array("h", buf)
        if sys.byteorder != "little":
            pcm.byteswap()
        return frames, rate, pcm.tobytes(), "libsndfile-flac"
    finally:
        lib.sf_close(handle)


def verify_audio(project, item):
    path = pinned(under(project, item["audio"]), item["sha256"])
    readers = {".wav": read_wave, ".flac": read_flac}
    if path.suffix.lower() not in readers:
        raise ValueError("Unsupported frozen audio format")
    frames, rate, pcm, decoder = readers[path.suffix.lower()](path, item)
    if len(pcm) != frames * 2 or sha256(pcm).hexdigest() != item["pcm_sha256"]:
        raise ValueError("Decoded PCM bytes differ from frozen evidence")
    return {"frames": frames, "sample_rate": rate, "decoder": decoder}


def read_release(project, path, pin, task, samples):
    receipt = json.loads(pinned(path / "receipt.json", pin).read_bytes())
    names = ("assets.jsonl", *(f"{split}.jsonl" for split in SPLITS), "gold.private.jsonl")
    manifest = {name: digest(receipt["outputs"][name]["sha256"]) for name in names}
    file = {name: pinned(path / name, manifest[name]) for name in names if name != "gold.private.jsonl"}
    group_field = GROUP_FIELDS[task]
    assets = {}
    owners, recordings = {}, {}
    for asset in rows(file["assets.jsonl"]):
        key, split, group = asset["id"], asset["split"], asset[group_field]
        if not key or not group or key in assets or split not in SPLITS:
            raise ValueError("Missing or repeated audio identity or speaker/uploader")
        if owners.setdefault(group, split) != split or recordings.setdefault(digest(asset["pcm_sha256"]), split) != split:
            raise ValueError("Source group or exact PCM appears in multiple splits")
        assets[key] = asset
    counts, checked, used = {}, {}, set()
    split_sets = {}
    for split in SPLITS:
        cohort = {}
        for row in rows(file[f"{split}.jsonl"]):
            key = row["id"]
            if key in used or key not in assets:
                raise ValueError("Audio manifest has missing or repeated asset joins")
            used.add(key)
            item = assets[key]
            audio, = row["audios"]
            if Path(audio) != Path(item["audio"]) or item["split"] != split:
                raise ValueError("SFT row does not use the exact advertised audio asset")
            roles = ["user"] if split == "test" else ["user", "assistant"]
            if [value["role"] for value in row["messages"]] != roles:
                raise ValueError("Unexpected supervised role or possible holdout target leakage")
            if any(not isinstance(value["content"], str) or not value["content"].strip()
                   for value in row["messages"]):
                raise ValueError("Audio prompt or required training target is empty")
            cohort[key] = item
        groups = {asset[group_field] for asset in cohort.values()}
        declared = receipt["counts"][split]
        if len(cohort) != declared["rows"] or len(groups) != declared["groups"]:
            raise ValueError("Observed rows or source group totals differ from the release receipt")
        if any(type(item["frames"]) is not int or type(item["sample_rate"]) is not int or
               item["frames"] <= 0 or item["sample_rate"] <= 0 for item in cohort.values()):
            raise ValueError("Invalid audio sample metadata")
        counts[split] = {"rows": len(cohort), "groups": len(groups),
                         "archive_rows": dict(Counter(a.get("archive_id", a.get("archive_group")) for a in cohort.values())),
                         "seconds": round(sum(a["frames"] / a["sample_rate"] for a in cohort.values()), 4)}
        order = sorted(cohort, key=lambda key: sha256(key.encode("utf-8")).digest())
        checked[split] = [verify_audio(project, cohort[key]) for key in order[:samples]]
        split_sets[split] = (set(cohort), groups, {asset["pcm_sha256"] for asset in cohort.values()})
    if used != assets.keys():
        raise ValueError("Asset manifest has members not used by the claimed release")
    return {"receipt_sha256": pin, "counts": counts, "decoded_pcm": checked, "manifest_sha256": manifest,
            "blind_answers_read": False}, split_sets


def compare(a, b):
    left, left_sets = a
    right, right_sets = b
    holdouts = {}
    for split in ("dev", "test"):
        holdouts[split] = all(left_values == right_values
                              for left_values, right_values in zip(left_sets[split], right_sets[split]))
        holdouts[split] &= left["manifest_sha256"][f"{split}.jsonl"] == right["manifest_sha256"][f"{split}.jsonl"]
    holdouts["reference"] = left["manifest_sha256"]["gold.private.jsonl"] == right["manifest_sha256"]["gold.private.jsonl"]
    return {"same_holdout": all(holdouts.values()), "compared_holdouts": holdouts,
            "train_intersection": {key: len(x & y) for key, x, y in zip(
                ("ids", "groups", "pcm"), left_sets["train"], right_sets["train"])},
            "cross_release_train_to_holdout_group_overlap": len(
                left_sets["train"][1] & (right_sets["dev"][1] | right_sets["test"][1])
                | right_sets["train"][1] & (left_sets["dev"][1] | left_sets["test"][1])),
            "cross_release_train_to_holdout_pcm_overlap": len(
                left_sets["train"][2] & (right_sets["dev"][2] | right_sets["test"][2])
                | right_sets["train"][2] & (left_sets["dev"][2] | left_sets["test"][2]))}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--task", choices=GROUP_FIELDS, required=True)
    parser.add_argument("--release", action="append", nargs=2, metavar=("PATH", "SHA256"), required=True)
    parser.add_argument("--decode-per-split", type=int, default=2)
    args = parser.parse_args()
    if not 0 <= args.decode_per_split <= MEDIA_LIMIT or len(args.release) > 2:
        parser.error(f"Use one or two releases and no more than {MEDIA_LIMIT} decoded samples per split")
    project = args.project.resolve(strict=True)
    described = {path: read_release(project, under(project, path), pin, args.task, args.decode_per_split)
                 for path, pin in args.release}
    result = {"task": args.task, "releases": {name: fact for name, (fact, _) in described.items()}}
    if len(described) == 2:
        result["comparison"] = compare(*described.values())
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
