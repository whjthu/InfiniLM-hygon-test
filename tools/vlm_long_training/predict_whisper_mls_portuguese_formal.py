"""Decode the fixed official MLS Portuguese set with one independently qualified model."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from audio_release_preflight import checksum, pinned, rows, under
from score_whisper_asr import by_id
from whisper_mls_portuguese import configure_prefix, pcm_bytes
from whisper_mls_portuguese_dev import MAX_NEW, VIEW_KEYS


AUTHORITY = "95b4a48821311e7ead92b1d84fbf10206c4e9b659b626d988dd03d68f5b65f17"
VIEW = "b4b8304b0e5290a054f7ab1cc52e80a08762f9109aa05a21258a70ef932b2a5e"
MODELS = "9d98f603e0922fa6e3b11cca923b632481848fb83e6555dcc4d79f6befce3384"
COUNT = 871
ARMS = ("base","token-mean","utterance-mean")


def load_scope(project, authority_path, view_path):
    authority=json.loads(pinned(authority_path,AUTHORITY).read_bytes())
    assets=authority["prediction_inputs"]
    if (authority["decision"]!="authorized_for_fixed_official_test_scoring_only"
            or authority["comparison"]!=["unadapted_pinned_base","token-mean","utterance-mean"]
            or authority["counts"]!={"rows":COUNT,"groups":10} or authority["training_authorized"] is not False
            or assets["sha256"]!=VIEW or Path(assets["path"])!=view_path or view_path.stat().st_size!=assets["bytes"]):
        raise ValueError("Official waveform cohort differs from the exact published authority")
    private=Path(authority["private_scoring_gold"]["path"])
    training=project/"datasets/multimodal-releases/mls-portuguese-speaker-heldout-asr-v1"
    if any(path.exists() for path in (private,training/"train.jsonl",training/"dev.jsonl",training/"test.jsonl",
                                      training/"media/train",training/"media/dev")):
        raise ValueError("Training and private reference must be absent from the prediction container")
    waveform_keys=set(VIEW_KEYS)
    batch=by_id(rows(pinned(view_path,VIEW)))
    if len(batch)!=COUNT or any(set(row)!=waveform_keys for row in batch.values()):
        raise ValueError("Prediction worker requires exactly 871 frozen waveform-only rows")
    return batch


def checkpoint_binding(finished_root, arm, plan_sha256, receipt_sha256):
    if arm=="base":
        if plan_sha256 is not None or receipt_sha256 is not None:
            raise ValueError("The unadapted base cannot load a candidate checkpoint")
        return None, None
    if not plan_sha256 or not receipt_sha256:
        raise ValueError("A trained arm requires its own native full-dose checkpoint")
    completion=json.loads((finished_root/"controller-result.json").read_bytes())
    if (completion["state"]!="TRAINING_COMPLETE_INDEPENDENT_EFFECT_PENDING"
            or set(completion["arms"])!={"token-mean","utterance-mean"}):
        raise ValueError("Both original training arms must complete before opening the official test")
    evidence=completion["arms"][arm]
    if (evidence["native"][2:4]!=["COMPLETED","0:0"] or evidence["updates"]!=2400
            or evidence["examples"]!=38400 or evidence["checkpoints"]["2400"]["sha256"]!=receipt_sha256
            or evidence["independent_checkpoint_readback"]["checkpoint_sha256"]!=receipt_sha256):
        raise ValueError("Checkpoint lacks original native 2400-step and independent CPU qualification")
    checkpoint=finished_root/arm/"checkpoint-2400"
    metadata=json.loads(pinned(checkpoint/"receipt.json",receipt_sha256).read_bytes())
    if (metadata["plan_sha256"]!=plan_sha256 or metadata["step"]!=2400 or metadata["next_occurrence"]!=38400
            or metadata["accumulation_position"]!=0 or len(metadata["ranks"])!=8):
        raise ValueError("Full scheduled dose or actual checkpoint rank count differs")
    adapter=checkpoint/"adapter"
    if set(metadata["adapter_files"])!={"adapter_config.json","adapter_model.safetensors"}:
        raise ValueError("Expected exactly the original saved LoRA configuration and weights")
    for name, pin in metadata["adapter_files"].items():
        pinned(adapter/name,pin)
    return adapter,metadata["adapter_files"]["adapter_model.safetensors"]


def predict(project, planned, model_assets, output, artifact, arm, adapter, adapter_sha256):
    import numpy as np
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if torch.cuda.device_count()!=1:
        raise ValueError("Official prediction requires one actual assigned DCU")
    spec=json.loads(pinned(model_assets,MODELS).read_bytes())
    if torch.version.hip!=spec["hip"]:
        raise ValueError("Unexpected native Whisper inference runtime")
    model_root=Path(spec["model_root"]).resolve(strict=True)
    for name, expected in spec["model_assets"].items():
        asset=model_root/name
        if Path(name).name!=name or asset.stat().st_size!=expected["bytes"]:
            raise ValueError("A frozen Whisper base file has changed")
        pinned(asset,expected["sha256"])
    processor=WhisperProcessor.from_pretrained(model_root,local_files_only=True)
    prefix=configure_prefix(processor)
    model=WhisperForConditionalGeneration.from_pretrained(
        model_root,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval()
    if adapter is not None:
        from peft import PeftModel

        model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False,local_files_only=True).eval()
    counts=Counter()
    with output.open("x",encoding="utf-8",newline="\n") as stream:
        for item in planned.values():
            record={"id":item["id"],"pcm_md5":item["pcm_md5"],"view_sha256":VIEW}
            try:
                pcm,_=pcm_bytes(project,item)
                raw=np.frombuffer(pcm,dtype="<i2").astype(np.float32)/32768.
                features=processor(raw,sampling_rate=16000,return_tensors="pt").input_features
                if tuple(features.shape)!=(1,128,3000) or not torch.isfinite(features).all():
                    raise ValueError("Unexpected native Whisper feature shape")
                with torch.inference_mode():
                    sequence=model.generate(input_features=features.cuda().to(torch.bfloat16),
                        language="portuguese",task="transcribe",return_timestamps=False,num_beams=1,
                        do_sample=False,max_new_tokens=MAX_NEW,return_dict_in_generate=True).sequences[0].tolist()
                if tuple(sequence[:len(prefix)])!=prefix:
                    raise ValueError("Native Portuguese decode prefix differs")
                count=len(sequence)-len(prefix)
                if sequence[-1]==processor.tokenizer.eos_token_id:
                    status,text="ok",processor.tokenizer.decode(sequence,skip_special_tokens=True)
                else:
                    status,text=("cap" if count>=MAX_NEW else "failed"),""
                record.update(status=status,text=text,output_tokens=count)
            except (OSError,ValueError,RuntimeError) as error:
                record.update(status="failed",text="",error_type=type(error).__name__)
            counts[record["status"]]+=1
            print(json.dumps(record,ensure_ascii=False,sort_keys=True),file=stream,flush=True)
    receipt={"arm":arm,"planned":COUNT,"counts":dict(counts),"view_sha256":VIEW,
             "predictions_sha256":checksum(output),"adapter_sha256":adapter_sha256,"model_assets_sha256":MODELS,
             "max_new_tokens":MAX_NEW,"beams":1,"greedy":True,"gold_mounted":False}
    with artifact.open("x",encoding="utf-8",newline="\n") as stream:
        print(json.dumps(receipt,sort_keys=True,allow_nan=False),file=stream)


def main():
    parser=ArgumentParser(description=__doc__)
    for name in ("project","authority","waveform-view","model-assets","training-evidence","output","receipt"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--arm",choices=ARMS,required=True)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--preflight-only",action="store_true")
    args=parser.parse_args()
    root=args.project.resolve(strict=True)
    planned=load_scope(root,under(root,args.authority),under(root,args.waveform_view))
    if args.preflight_only:
        print(json.dumps({"rows":len(planned),"view_sha256":VIEW,"private_reference_mounted":False,"prediction":False}))
        return
    evidence=under(root,args.training_evidence)
    adapter,pin=checkpoint_binding(evidence,args.arm,args.plan_sha256,args.checkpoint_sha256)
    predict(root,planned,under(root,args.model_assets),under(root,args.output.parent)/args.output.name,
             under(root,args.receipt.parent)/args.receipt.name,args.arm,adapter,pin)


if __name__=="__main__":
    main()
