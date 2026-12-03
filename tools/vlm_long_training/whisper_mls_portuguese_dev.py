"""Freeze text-free Portuguese development inputs, decode, and score separately."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from audio_release_preflight import checksum, pinned, rows, under
from score_whisper_asr import by_id, paired
from whisper_mls_portuguese import RELEASE, configure_prefix, pcm_bytes, release, score


VIEW_KEYS = ("id", "audio_filepath", "sample_rate", "frames", "sha256", "pcm_md5")
MAX_NEW = 256


def destination(project, path):
    parent = under(project, path.parent)
    return parent / path.name


def save(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        print(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False), file=f)


def make_view(project, release_root, path, receipt_path):
    _, cohorts = release(project, release_root)
    planned = cohorts["dev"]
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for item in planned:
            print(json.dumps({key: item[key] for key in VIEW_KEYS}, sort_keys=True), file=f)
    save(receipt_path, {"schema": 1, "view_sha256": checksum(path), "release": RELEASE,
                        "rows": len(planned), "groups": len({r["speaker"] for r in planned}),
                        "contains_reference": False, "official_test_accessed": False})


def read_view(path, pin):
    planned = by_id(rows(pinned(path,pin)))
    if len(planned)!=826 or any(set(item)!=set(VIEW_KEYS) for item in planned.values()):
        raise ValueError("Prediction worker requires exactly 826 frozen waveform-only rows")
    return planned


def predict(project, view, view_sha, model_assets, model_assets_sha, output, receipt, shard, shards):
    import numpy as np
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if not 0 <= shard < shards <= 826 or torch.cuda.device_count()!=1:
        raise ValueError("A development prediction shard requires one assigned DCU")
    spec = json.loads(pinned(model_assets,model_assets_sha).read_bytes())
    if torch.version.hip!=spec["hip"]:
        raise ValueError("HIP runtime does not bind the known Whisper base")
    model_root = Path(spec["model_root"]).resolve(strict=True)
    for name, expect in spec["model_assets"].items():
        path = model_root/name
        if Path(name).name!=name or not path.is_file() or path.stat().st_size!=expect["bytes"]:
            raise ValueError("A frozen Whisper base asset differs")
        pinned(path, expect["sha256"])
    processor = WhisperProcessor.from_pretrained(model_root,local_files_only=True)
    prefix=configure_prefix(processor)
    model=WhisperForConditionalGeneration.from_pretrained(
        model_root, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    planned=list(read_view(view,view_sha).values())[shard::shards]
    counts=Counter()
    with output.open("x",encoding="utf-8",newline="\n") as f:
        for item in planned:
            record={"id":item["id"],"pcm_md5":item["pcm_md5"],"view_sha256":view_sha}
            try:
                pcm,_=pcm_bytes(project,item)
                raw=np.frombuffer(pcm,dtype="<i2").astype(np.float32)/32768.
                features=processor(raw,sampling_rate=16000,return_tensors="pt").input_features
                if tuple(features.shape)!=(1,128,3000) or not torch.isfinite(features).all():
                    raise ValueError("Unexpected native features")
                with torch.inference_mode():
                    sequence=model.generate(input_features=features.cuda().to(torch.bfloat16),
                        language="portuguese",task="transcribe",return_timestamps=False,num_beams=1,
                        do_sample=False,max_new_tokens=MAX_NEW,return_dict_in_generate=True).sequences[0].tolist()
                if tuple(sequence[:len(prefix)])!=prefix:
                    raise ValueError("Wrong native Portuguese decode prefix")
                if sequence[-1]==processor.tokenizer.eos_token_id:
                    status,text="ok",processor.tokenizer.decode(sequence,skip_special_tokens=True)
                else:
                    status,text=("cap" if len(sequence)-len(prefix)>=MAX_NEW else "failed"),""
                record.update(status=status,text=text,output_tokens=len(sequence)-len(prefix))
            except (OSError,ValueError,RuntimeError) as error:
                record.update(status="failed",text="",error_type=type(error).__name__)
            counts[record["status"]]+=1
            print(json.dumps(record,ensure_ascii=False,sort_keys=True),file=f,flush=True)
    save(receipt,{"schema":1,"view_sha256":view_sha,"checkpoint":"base","model_assets_sha256":model_assets_sha,
                  "shard":shard,"shards":shards,"counts":dict(counts),"planned":len(planned),
                  "decode":{"language":"portuguese","beams":1,"greedy":True,"max_new_tokens":MAX_NEW},
                  "predictions_sha256":checksum(output)})


def score_all(project, release_dir, view, view_sha, bindings, output):
    _, cohorts=release(project,release_dir)
    expected=by_id(cohorts["dev"])
    planned=read_view(view,view_sha)
    if planned!={key:{name: reference[name] for name in VIEW_KEYS} for key,reference in expected.items()}:
        raise ValueError("Reference and text-free waveform plan disagree")
    reports,grouped={},{}
    for arm,path,pin in bindings:
        if arm in reports:
            raise ValueError("Specify one merged prediction file per arm")
        predicted=by_id(rows(pinned(under(project,path),pin)))
        if any(record["view_sha256"]!=view_sha for record in predicted.values()):
            raise ValueError("A prediction belongs to a different development view")
        groups,result=score(cohorts["dev"],predicted)
        grouped[arm]=groups
        reports[arm]={"summary":result,"groups":dict(groups),"predictions_sha256":pin}
    if "base" not in reports:
        raise ValueError("Provide the independent original base control")
    save(output,{"view_sha256":view_sha,"release":RELEASE,"cohort":"public development only",
                 "arms":reports,"paired_against_base":{arm:paired(grouped["base"],groups,10000)
                    for arm,groups in grouped.items() if arm!="base"}})


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("make-view","predict","score"))
    p.add_argument("project",type=Path)
    p.add_argument("view",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--release",type=Path)
    p.add_argument("--view-sha")
    p.add_argument("--model-assets",type=Path)
    p.add_argument("--model-assets-sha")
    p.add_argument("--receipt",type=Path)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--predictions",nargs=3,action="append",default=[],metavar=("ARM","FILE","SHA256"))
    a=p.parse_args()
    project=a.project.resolve(strict=True)
    output=destination(project,a.output)
    if a.action=="make-view":
        make_view(project,under(project,a.release),destination(project,a.view),output)
    elif a.action=="predict":
        predict(project,under(project,a.view),a.view_sha,a.model_assets,a.model_assets_sha,
                output,destination(project,a.receipt),a.shard,a.shards)
    else:
        score_all(project,under(project,a.release),under(project,a.view),a.view_sha,a.predictions,output)


if __name__=="__main__":
    main()
