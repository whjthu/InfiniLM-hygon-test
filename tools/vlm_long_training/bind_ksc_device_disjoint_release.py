"""Bind the published Kazakh device-disjoint release to the native Whisper reader."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from audio_release_preflight import checksum, pinned, rows, under


OFFICIAL_PINS = {
    "receipt.json": "0a91d8085f2e4bfc259337c43e1cc1ec8237ee85ac7bdb9027c6661387f26252",
    "train.jsonl": "0bc833bfdb139d7e269cdcb7da8d57b79d882f52a6dec870ddc093866f94be3b",
    "dev.jsonl": "f2cea8d0865e25b0efa13caa64ef9ef99c50b0f4324d803bb140f8d8dafc6351",
}
PREVIOUS = "78a8d83f1f30f0c38397cfa7bb74d8dd1bca9665d33f8b2cdec52ab19a69e6fe"


def normalize(row):
    if row["language"] != "kk" or row["rate"] != 16000 or not 0 < row["frames"] <= 480000:
        raise ValueError("Expected a whole original 16-kHz Kazakh utterance")
    if not row["audio"].lower().endswith(".flac") or not row["device_id"] or not row["text"].strip():
        raise ValueError("Missing device, native audio or original transcript")
    return {
        "id": row["id"], "audio": row["audio"], "device": row["device_id"], "language": "kk",
        "text": row["text"], "audio_sha256": row["sha256"], "pcm_md5": row["pcm_md5"],
        "seconds": row["frames"] / 16000, "sample_rate": 16000,
    }


def fingerprint(row):
    return tuple(row[key] for key in ("id","device","audio_sha256","pcm_md5","sample_rate","seconds","text"))


def bind(official, prior, output):
    for name, pin in OFFICIAL_PINS.items():
        pinned(official/name,pin)
    receipt=json.loads((official/"receipt.json").read_bytes())
    if (receipt["version_id"] != "ksc-kazakh-device-disjoint-asr-v1"
            or receipt["speaker_id_available"] is not False):
        raise ValueError("Wrong receipt or unsupported independent speaker claim")
    old=json.loads(pinned(prior/"prepared.json",PREVIOUS).read_bytes())
    if old["task_id"]!="ksc-whisper-turbo-asr-2448-v1" or output.exists():
        raise ValueError("Existing portfolio identity and a unique output are required")
    report={}
    shared={"ids":set(),"pcm":set()}
    cohort={}
    with TemporaryDirectory(dir=output.parent,prefix=".ksc-source-") as temporary:
        target=Path(temporary)/output.name
        target.mkdir(mode=0o700)
        for split in ("train","dev"):
            name=split+".jsonl"
            previous=pinned(prior/name,old["outputs"][split]["sha256"])
            comparison={row["id"]:fingerprint(row) for row in rows(previous)}
            counts=Counter()
            unchanged=0
            with (target/name).open("x",encoding="utf-8") as writer:
                for raw in rows(official/name):
                    row=normalize(raw)
                    if row["id"] in shared["ids"] or row["pcm_md5"] in shared["pcm"]:
                        raise ValueError("Duplicate identity or PCM across the selected training and development releases")
                    shared["ids"].add(row["id"])
                    shared["pcm"].add(row["pcm_md5"])
                    unchanged+=comparison.pop(row["id"],None)==fingerprint(row)
                    counts[row["device"]]+=1
                    writer.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
            cohort[split]=set(counts)
            count=sum(counts.values())
            report[split]={"file":name,"rows":count,"device_groups":len(counts),"unchanged_previous_occurrences":unchanged,
                           "prior_ids_absent_in_this_split":len(comparison),"sha256":checksum(target/name),
                           "source_sha256":OFFICIAL_PINS[name]}
        if cohort["train"] & cohort["dev"]:
            raise ValueError("A published training device appears in the held-out development cohort")
        copyfile(prior/"model-files.json",target/"model-files.json")
        proof={"schema":"bw1000.ksc-whisper-device-disjoint-native-inputs.v1","task_id":old["task_id"],
               "release_path":str(official),"release_sha256":OFFICIAL_PINS["receipt.json"],"outputs":report,
               "model_files_sha256":checksum(target/"model-files.json"),"train_dev_shared_devices":0,
               "official_test_mounted":False,"speaker_id_available":False,"formal_training_authorized":False}
        (target/"prepared.json").write_text(json.dumps(proof,ensure_ascii=False,sort_keys=True)+"\n",encoding="utf-8")
        target.rename(output)
    return dict(proof,prepared_sha256=checksum(output/"prepared.json"))


def main():
    parser=ArgumentParser(description=__doc__)
    for arg in ("project","official","prior","output"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    root=args.project.resolve(strict=True)
    print(json.dumps(bind(under(root,args.official),under(root,args.prior),under(root,args.output.parent)/args.output.name),
                     sort_keys=True))


if __name__=="__main__":
    main()
