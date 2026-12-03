"""Compare joined audio and per-utterance ASR using identical LibriSpeech samples."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import wave

from audio_release_preflight import checksum, pinned, read_flac, rows, under
from score_whisper_asr import arm, by_id, paired, tokens
from whisper_audio_ddp8 import verify_model_files


ARMS = ("individual_utterances", "joined_audio")
RATE = 16000
MAX_NEW_TOKENS = 256


def intake(project, spec, pilot):
    root = under(project, Path(spec["release"]))
    upstream = under(project, Path(spec["upstream"]))
    receipt = json.loads(pinned(root / "receipt.json", spec["receipt_sha256"]).read_bytes())
    original = json.loads(pinned(upstream / "receipt.json", spec["upstream_receipt_sha256"]).read_bytes())
    if receipt["counts"]["test"] != {"groups": 9, "rows": 160} or original["counts"]["test"]["rows"] != 512:
        raise ValueError("Unexpected final evaluation denominator")
    prompts = by_id(rows(pinned(root / "test.jsonl", spec["test_sha256"])))
    derived = by_id(item for item in rows(pinned(root / "assets.private.jsonl", spec["assets_sha256"]))
                    if item["split"] == "test")
    source = by_id(item for item in rows(pinned(upstream / "assets.jsonl", spec["upstream_assets_sha256"]))
                   if item["split"] == "test")
    if prompts.keys() != derived.keys() or len(prompts) != 160 or len(source) != 512:
        raise ValueError("Chapter and upstream evidence are not the locked test sets")
    offsets, used, speakers = {}, set(), Counter()
    for ident, example in prompts.items():
        item = derived[ident]
        ids, positions = item["component_ids"], item["sample_boundaries"]
        group = str(item["group"])
        if (len(ids) < 2 or len(set(ids)) != len(ids) or used.intersection(ids) or len(positions) != len(ids) + 1
                or positions[0] != 0 or item["sample_rate"] != RATE
                or [msg["role"] for msg in example["messages"]] != ["user"]):
            raise ValueError("Repeated or mixed component, wrong boundaries or label present")
        parts = [source[key] for key in ids]
        names = [key.split("-") for key in ids]
        if (len({tuple(part[:2]) for part in names}) != 1 or
                any(right != left + 1 for left, right in zip([int(x[-1]) for x in names], [int(x[-1]) for x in names][1:]))
                or any(str(part["speaker_group"]) != group or part["sample_rate"] != RATE for part in parts)
                or [part["sha256"] for part in parts] != item["component_sha256"]
                or [b-a for a,b in zip(positions, positions[1:])] != [part["frames"] for part in parts]):
            raise ValueError("Chapter order, native sampling interval, or original utterance identity differs")
        joined, = example["audios"]
        path = pinned(under(project, Path(joined)), item["audio_sha256"])
        with wave.open(str(path), "rb") as snd:
            headers = (snd.getnchannels(), snd.getsampwidth(), snd.getframerate(), snd.getnframes())
            if headers != (1, 2, RATE, positions[-1]) or not 240000 <= positions[-1] <= 640000:
                raise ValueError("Chapter PCM does not use the frozen 15–40s duration and format")
        offsets[ident] = (path, parts, positions[-1], group)
        speakers[group] += 1
        used.update(ids)
    if len(speakers) != 9:
        raise ValueError("Expected nine held-out speakers")
    selected = sorted(offsets)
    if pilot:
        kept = Counter()
        selected = [ident for ident in sorted(offsets, key=lambda key: (offsets[key][2] <= RATE*30, key))
                    if keep_speaker(kept, offsets[ident][3])]
    return root, offsets, selected


def keep_speaker(counts, speaker):
    counts[speaker] += 1
    return counts[speaker] <= 2


def load_native_pair(project, record):
    path, parts, frames, speaker = record
    with wave.open(str(path), "rb") as snd:
        joined = snd.readframes(frames)
    clips = []
    for piece in parts:
        source_path = pinned(under(project, Path(piece["audio"])), piece["sha256"])
        _, _, pcm, _ = read_flac(source_path, piece)
        if sha256(pcm).hexdigest() != piece["pcm_sha256"]:
            raise ValueError("Original utterance PCM bytes changed")
        clips.append(pcm)
    if joined != b"".join(clips):
        raise ValueError("Joined audio changed native samples or inserted padding")
    return joined, clips


def transcribe(model, processor, pcm):
    import numpy as np
    import torch

    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    features = processor(audio, sampling_rate=RATE, return_tensors="pt", truncation=False,
                         padding="longest", return_attention_mask=True)
    if features.input_features.shape[-1] < (len(audio) - 160) // 160:
        raise ValueError("Feature extraction silently truncated the audio")
    with torch.inference_mode():
        result = model.generate(input_features=features.input_features.to("cuda", dtype=torch.bfloat16),
                                attention_mask=features.attention_mask.to("cuda"),
                                language="english", task="transcribe", do_sample=False, num_beams=1,
                                return_timestamps=True, max_new_tokens=MAX_NEW_TOKENS)
    output = result[0].tolist()
    if len(output) >= MAX_NEW_TOKENS:
        return "cap", ""
    return "ok", processor.tokenizer.decode(output, skip_special_tokens=True)


def predict(project, spec, offsets, selected, output, cached, pilot_sha):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if torch.version.hip != spec["hip"] or torch.cuda.device_count() != 1:
        raise ValueError("Use the verified single-DCU Whisper runtime")
    weights = verify_model_files(spec)
    processor = WhisperProcessor.from_pretrained(weights, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        weights, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    from contextlib import ExitStack

    with ExitStack() as stack:
        outputs = {name: stack.enter_context((output / (name + ".jsonl")).open("x", encoding="utf-8")) for name in ARMS}
        for i, ident in enumerate(selected):
            if ident in cached[ARMS[0]]:
                for name in ARMS:
                    print(json.dumps(cached[name][ident], ensure_ascii=False, allow_nan=False), file=outputs[name], flush=True)
                continue
            joined, clips = load_native_pair(project, offsets[ident])
            for name in (ARMS if i % 2 == 0 else ARMS[::-1]):
                texts = []
                status = "ok"
                try:
                    for audio in ([joined] if name == "joined_audio" else clips):
                        outcome, text = transcribe(model, processor, audio)
                        if outcome != "ok":
                            status = outcome
                        texts.append(text)
                except (ValueError, RuntimeError, TypeError, OSError):
                    status = "failed"
                row = {"id": ident, "pcm_sha256": sha256(joined).hexdigest(), "status": status,
                       "text": " ".join(piece.strip() for piece in texts) if status == "ok" else ""}
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=outputs[name], flush=True)
    with (output / "prediction-receipt.json").open("x", encoding="utf-8") as f:
        json.dump({"step": f'{os.environ["SLURM_JOB_ID"]}.{os.environ["SLURM_STEP_ID"]}',
                   "gold_read": False, "ids": selected,
                   "reused_pairs": len(cached[ARMS[0]]), "pilot_prediction_receipt_sha256": pilot_sha,
                   "sha256": {name: checksum(output / (name + ".jsonl")) for name in ARMS}}, f)


def reuse_pilot(path, receipt_sha, expected):
    report = json.loads(pinned(path / "prediction-receipt.json", receipt_sha).read_bytes())
    ids = set(report["ids"])
    if report["gold_read"] is not False or not ids or not ids < set(expected) or len(ids) != len(report["ids"]):
        raise ValueError("Pilot predictions do not bind a strict subset of this same release")
    cached = {name: by_id(rows(pinned(path / (name + ".jsonl"), report["sha256"][name]))) for name in ARMS}
    if any(rows.keys() != ids for rows in cached.values()):
        raise ValueError("Pilot prediction rows do not bind the same IDs in both arms")
    return cached


def score(project, root, spec, offsets, selected, output):
    terminal = json.loads((output / "prediction-receipt.json").read_bytes())
    step = terminal["step"]
    lines = subprocess.check_output(["sacct", "-nP", "-j", step, "-o", "JobIDRaw,State,ExitCode"],
                                    text=True, timeout=15).splitlines()
    if f"{step}|COMPLETED|0:0" not in lines or terminal["gold_read"] is not False or selected != terminal["ids"]:
        raise ValueError("The exact paired predictions are not complete")
    gold = by_id(rows(pinned(root / "gold.private.jsonl", spec["gold_sha256"])))
    if gold.keys() != offsets.keys():
        raise ValueError("Gold IDs do not cover the original full denominator")
    reference = {}
    for ident in selected:
        pcm, _ = load_native_pair(project, offsets[ident])
        label = tokens(gold[ident]["transcript"])
        if not label:
            raise ValueError("Empty original transcript")
        reference[ident] = label, offsets[ident][3], sha256(pcm).hexdigest()
    compared = {name: arm(reference, by_id(rows(pinned(output / (name + ".jsonl"), terminal["sha256"][name]))))
                for name in ARMS}
    answer = {"step": step, "pairs": len(selected), "speakers": len({item[1] for item in reference.values()}),
              "arms": {name: item[1] for name, item in compared.items()},
              "joined_minus_individual": paired(*(compared[name][0] for name in ARMS), bootstrap=2000),
              "scope": "full" if len(selected) == 160 else "pilot"}
    with (output / "score.json").open("x", encoding="utf-8") as f:
        json.dump(answer, f, allow_nan=False)
    print(json.dumps(answer, allow_nan=False))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("verify", "predict", "score"))
    for name in ("project", "claim"):
        p.add_argument(name, type=Path)
    p.add_argument("--claim-sha256", required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--reuse-pilot", type=Path)
    p.add_argument("--reuse-pilot-sha256")
    args = p.parse_args()
    project = args.project.resolve(strict=True)
    spec = json.loads(pinned(args.claim, args.claim_sha256).read_bytes())
    root, offsets, selected = intake(project, spec, args.pilot)
    if args.action == "verify":
        for ident in selected:
            load_native_pair(project, offsets[ident])
        print(json.dumps({"pairs": len(selected), "distinct_speakers": len({offsets[key][3] for key in selected}),
                          "over_30_seconds": sum(offsets[key][2] > RATE * 30 for key in selected), "gold_read": False}))
    elif args.action == "predict":
        if args.pilot:
            cached = {name: {} for name in ARMS}
        else:
            if (not args.reuse_pilot or not args.reuse_pilot_sha256
                    or args.reuse_pilot_sha256 != spec.get("pilot_prediction_receipt_sha256")):
                p.error("A full score must preserve the original pilot predictions")
            cached = reuse_pilot(under(project, args.reuse_pilot), args.reuse_pilot_sha256, selected)
        predict(project, spec, offsets, selected, under(project, args.output), cached,
                None if args.pilot else args.reuse_pilot_sha256)
    else:
        score(project, root, spec, offsets, selected, under(project, args.output))


if __name__ == "__main__":
    main()
