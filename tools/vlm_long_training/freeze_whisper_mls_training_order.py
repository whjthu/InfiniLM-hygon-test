"""Freeze the exact dose and train-only order for a matched Portuguese study."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from audio_release_preflight import checksum, under
from whisper_mls_portuguese_train import BATCH, RELEASE, SEED, UPDATES, cpu_lock, schedule


def freeze(project, release_root, lock_path, lock_pin, target):
    prefix, lock = cpu_lock(lock_path, lock_pin)
    planned = schedule(project, release_root)
    first_count = 37533
    if len(planned)!=UPDATES*BATCH or len({item["id"] for item in planned[:first_count]})!=first_count:
        raise ValueError("The first pass must contain the full corpus before any replay")
    if any(sha256(item["id"].encode()).hexdigest()!=reference["id_sha256"]
            for item, reference in zip(planned[:len(lock)], lock, strict=True)):
        raise ValueError("First two full optimizer batches must match the real CPU feature lock")
    batches_with_duplicates = [
        start//BATCH+1 for start in range(0,len(planned),BATCH)
        if len({row["id"] for row in planned[start:start+BATCH]})<BATCH
    ]
    if batches_with_duplicates:
        raise ValueError("At least one effective batch repeats an utterance")
    counts = Counter(row["id"] for row in planned)
    repeats = Counter(counts.values())
    if repeats!={1:36666, 2:867}:
        raise ValueError("Unexpected repeat distribution")
    ids = target / "ordered-waveforms.jsonl"
    with ids.open("x",encoding="utf-8",newline="\n") as stream:
        for position,item in enumerate(planned):
            print(json.dumps({"index":position,"id":item["id"],"pcm_md5":item["pcm_md5"],
                              "flac_sha256":item["sha256"],"frames":item["frames"]},sort_keys=True),file=stream)
    evidence = {
        "release_sha256":RELEASE,"cpu_lock_sha256":lock_pin,"ordered_waveforms_sha256":checksum(ids),
        "first32_native_cpu_matches":True,"seed":SEED,"horizon":UPDATES,"global_batch":BATCH,
        "prefix":prefix,"rows":len(planned),"unique":len(counts),"counts_by_exposures":dict(repeats),
        "total_frames":sum(item["frames"] for item in planned),"speaker_groups":len({row["speaker"] for row in planned}),
        "source_chapters":len({(row["speaker"],row["chapter"]) for row in planned}),
        "transcripts_written":False,"model_weights_loaded":False,"official_test_accessed":False,
        "planned_training_authorized":False,"batches_with_duplicate_utterances":batches_with_duplicates,
    }
    with (target / "dose.json").open("x",encoding="utf-8",newline="\n") as stream:
        print(json.dumps(evidence,sort_keys=True),file=stream)
    return evidence


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("release",type=Path)
    parser.add_argument("lock",type=Path)
    parser.add_argument("target",type=Path)
    parser.add_argument("--lock-sha",required=True)
    args=parser.parse_args()
    project=args.project.resolve(strict=True)
    target=under(project,args.target.parent)/args.target.name
    target.mkdir(mode=0o700)
    result=freeze(project,under(project,args.release),under(project,args.lock),args.lock_sha,target)
    print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    main()
