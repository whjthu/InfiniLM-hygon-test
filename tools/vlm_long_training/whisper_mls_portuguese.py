"""Bind and prepare the speaker-held-out MLS Portuguese Whisper workload."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import md5, sha256
import json
from math import isclose
from pathlib import Path
from random import Random
import re

from audio_release_preflight import pinned, read_flac, rows, under
from score_whisper_asr import accumulate, edits, rates, tokens
from whisper_audio_preflight import inspect_model


RELEASE = "13b4115dd2e6c4e966c0523fdda845b96f49a5d7125dcf36445e267b6944d915"
EXPECTED = {"train": (37533,42), "dev": (826,10)}
ID = re.compile(r"(?P<speaker>\d+)_(?P<chapter>\d+)_(?P<index>\d+)")


def release(project, root, receipt_sha=RELEASE, expected=EXPECTED):
    descriptor = json.loads(pinned(root/"receipt.json",receipt_sha).read_bytes())
    if (descriptor["dataset_id"]!="mls-portuguese-speaker-heldout-asr"
            or descriptor["private_test"]["included_in_release"] is not False
            or descriptor["private_test"]["audio_opened"] is not False
            or descriptor["private_test"]["transcripts_opened"] is not False):
        raise ValueError("Expected the documented train/dev-only Portuguese release")
    record_ids, speaker_owner, content_owner = set(), {}, {}
    data = {}
    for split,(count,groups) in expected.items():
        name = f"{split}.jsonl"
        source = under(project,descriptor["manifests"][name]["path"])
        if source!=root/name:
            raise ValueError("Manifest shares a different release namespace")
        cohort = list(rows(pinned(source,descriptor["manifests"][name]["sha256"])))
        for row in cohort:
            ident = row["id"]
            match = ID.fullmatch(ident)
            pcm = row["pcm_md5"]
            if (not match or ident in record_ids or match["speaker"]!=str(row["speaker"])
                    or match["chapter"]!=str(row["chapter"]) or row["sample_rate"]!=16000
                    or not 0<row["frames"] or not isclose(row["duration"]*16000,row["frames"],abs_tol=0.02)
                    or not row["text"].strip() or Path(row["audio_filepath"]).suffix.lower()!=".flac"
                    or not re.fullmatch(r"[0-9a-f]{32}",pcm)):
                raise ValueError("Invalid Portuguese recording identity or supervision")
            if (speaker_owner.setdefault(row["speaker"],split)!=split
                    or content_owner.setdefault(pcm,split)!=split):
                raise ValueError("A speaker or PCM appears in more than one cohort")
            record_ids.add(ident)
        if (len(cohort),len({r["speaker"] for r in cohort}))!=(count,groups):
            raise ValueError("The frozen Portuguese denominator differs")
        data[split] = cohort
    return descriptor,data


def pcm_bytes(project, item):
    source = under(project,item["audio_filepath"])
    frames, rate, pcm, decoder = read_flac(pinned(source,item["sha256"]),item)
    if (rate!=16000 or frames>480000 or md5(pcm,usedforsecurity=False).hexdigest()!=item["pcm_md5"]):
        raise ValueError("Actual Portuguese FLAC differs from metadata or exceeds the native 30s window")
    return pcm,decoder


def configure_prefix(processor):
    tokenizer = processor.tokenizer
    tokenizer.set_prefix_tokens(language="portuguese",task="transcribe",predict_timestamps=False)
    prefix = tuple(tokenizer.prefix_tokens)
    expected = tuple(tokenizer.convert_tokens_to_ids(t) for t in
                     ("<|startoftranscript|>","<|pt|>","<|transcribe|>","<|notimestamps|>"))
    if prefix!=expected or len(set(prefix))!=4:
        raise ValueError("Expected the native complete Portuguese transcription prefix")
    return prefix


def encode(project, processor, prefix, item):
    import numpy as np

    pcm,decoder = pcm_bytes(project,item)
    array = np.frombuffer(pcm,dtype="<i2").astype(np.float32)/32768.0
    feature = processor(array,sampling_rate=16000,return_tensors="np").input_features
    ids = processor.tokenizer(item["text"],add_special_tokens=True,truncation=False)["input_ids"]
    clean_ids = processor.tokenizer(item["text"],add_special_tokens=False,truncation=False)["input_ids"]
    if (tuple(feature.shape)!=(1,128,3000) or not np.isfinite(feature).all() or not clean_ids or len(ids)>448
            or ids!=[*prefix,*clean_ids,processor.tokenizer.eos_token_id]):
        raise ValueError("Full Portuguese labels or native feature geometry differed")
    evidence = dict(id_sha256=sha256(item["id"].encode()).hexdigest(),
         pcm_sha256=sha256(pcm).hexdigest(),features_sha256=sha256(feature.tobytes()).hexdigest(),
         labels_sha256=sha256(np.asarray(ids,dtype="<i8").tobytes()).hexdigest(),frames=item["frames"],
         lexical_tokens=len(clean_ids),supervised_tokens=len(ids)-1,decoder=decoder)
    return feature,ids,evidence


def selected(data, seed=20261204, batch=16, steps=2):
    order = list(data)
    Random(seed).shuffle(order)
    chosen = order[:batch*steps]
    if len(chosen)!=batch*steps or len({r["pcm_md5"] for r in chosen})!=len(chosen):
        raise ValueError("Insufficient independent audio in the frozen two-update schedule")
    return chosen


def cpu_preflight(project, root, assets, expected_assets_sha):
    import torch
    from transformers import WhisperProcessor

    if torch.cuda.is_available() or torch.cuda.device_count():
        raise ValueError("CPU preflight requires zero visible GPUs")

    spec = json.loads(pinned(assets,expected_assets_sha).read_bytes())
    base = Path(spec["model_root"]).resolve(strict=True)
    for name,info in spec["model_assets"].items():
        path = base/name
        if path.stat().st_size!=info["bytes"] or Path(name).name!=name:
            raise ValueError("The original Whisper asset metadata differs")
        if name!="model.safetensors":
            pinned(path,info["sha256"])
    model = inspect_model(base)
    receipt,data = release(project,root)
    stats = {}
    for split, cohort in data.items():
        stats[split] = dict(rows=len(cohort),groups=len({r["speaker"] for r in cohort}),
                           frames=sum(r["frames"] for r in cohort),
                           beyond_30s=sum(r["frames"]>480000 for r in cohort))
    if any(split["beyond_30s"] for split in stats.values()):
        raise ValueError("At least one original waveform exceeds 30s; preserve it and define an explicit full-input recipe")
    processor = WhisperProcessor.from_pretrained(base,local_files_only=True)
    prefix = configure_prefix(processor)
    coverage = {}
    for row in sorted(data["dev"],key=lambda r:sha256(r["id"].encode()).digest()):
        coverage.setdefault(row["speaker"],row)
    return dict(schema=1,release=RELEASE,manifests={k:v["sha256"] for k,v in receipt["manifests"].items()},
                prefix=list(prefix),counts=stats,model=model,model_payload_loaded=False,official_test_accessed=False,
                train_samples=[encode(project,processor,prefix,row)[2] for row in selected(data["train"])],
                dev_samples=[encode(project,processor,prefix,row)[2] for row in coverage.values()])


def score(cohort, predictions):
    evidence = {r["id"]:r for r in cohort}
    scores, case_statuses = defaultdict(Counter),Counter()
    if not predictions.keys()<=evidence.keys():
        raise ValueError("Predictions contain an unknown development utterance")
    for row in cohort:
        words = tokens(row["text"])
        if not words:
            raise ValueError("An original transcript lacks a scored word")
        guess,status = [],"missing"
        if row["id"] in predictions:
            item = predictions[row["id"]]
            status = item["status"]
            if status not in {"ok","failed","cap","missing"} or item["pcm_md5"]!=row["pcm_md5"]:
                raise ValueError("An independent prediction recorded the wrong waveform or disposition")
            if status=="ok":
                guess=tokens(item["text"])
                if not guess:status="empty"
        chars = "".join(words)
        accumulate(scores,(edits(words,guess),edits(chars,"".join(guess))),
                   (len(words),len(chars)),row["speaker"])
        case_statuses[status]+=1
    combined = sum(scores.values(),Counter())
    return scores,dict(planned=len(cohort),groups=len(scores),states=dict(case_statuses),**rates(combined),**combined)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("release",type=Path)
    p.add_argument("model_assets",type=Path)
    p.add_argument("--model-assets-sha",required=True)
    a=p.parse_args()
    project=a.project.resolve(strict=True)
    result=cpu_preflight(project,under(project,a.release),a.model_assets,a.model_assets_sha)
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
