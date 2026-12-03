"""Decode and score a frozen Whisper frequency-loss challenge on shared storage."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from audio_release_preflight import checksum, pinned, read_flac, rows, under
from score_whisper_asr import arm as score_arm, by_id, load_reference, paired
from whisper_audio_ddp8 import verify_model_files
from whisper_frequency_mask import apply, mask_parameters
from whisper_matched_eval import DECODE_LIMIT, bind_adapter, evaluation_inputs
from whisper_matched_sampler import document, member, release


MODE = "frequency-challenge24-v1"


def predict(args, spec):
    import numpy
    import torch
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if torch.version.hip != spec["hip"] or torch.cuda.device_count() != 1:
        raise ValueError("Expected one DCU and the pinned Whisper inference environment")
    planned, evidence = evaluation_inputs(args.project, spec, "test")
    adapter, checkpoint = bind_adapter(args, spec)
    model_root = verify_model_files(spec)
    processor = WhisperProcessor.from_pretrained(model_root, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_root, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    output = (args.project / args.output).resolve()
    if not output.is_relative_to(args.project):
        raise ValueError("The shared project must contain the private predictions")
    selected = planned[args.shard::args.shards]
    with output.open("x", encoding="utf-8", newline="\n") as sink:
        for row in selected:
            key = row["id"]
            source = evidence[key]
            pcm_pin = source["pcm_sha256"]
            mask = mask_parameters(pcm_pin, source["frames"], challenge=True)
            result = dict(id=key, pcm_sha256=pcm_pin, checkpoint_sha256=checkpoint, mask=mask, mode=MODE)
            try:
                media = pinned(under(args.project, source["audio"]), source["sha256"])
                n, hz, pcm, _ = read_flac(media, source)
                if n != source["frames"] or hz != 16000 or sha256(pcm).hexdigest() != pcm_pin:
                    raise ValueError("Blind input PCM differs from the frozen plan")
                signal = numpy.frombuffer(pcm, dtype="<i2").astype(numpy.float32) / 32768.0
                features = apply(processor(signal, sampling_rate=hz, return_tensors="pt").input_features, mask)
                if not torch.isfinite(features).all():
                    raise ValueError("Nonfinite challenge feature")
                with torch.inference_mode():
                    ids = model.generate(input_features=features.cuda().to(torch.bfloat16), language="english",
                        task="transcribe", return_timestamps=False, max_new_tokens=DECODE_LIMIT,
                        do_sample=False, num_beams=1, return_dict_in_generate=True).sequences[0].tolist()
                completed = bool(ids and ids[-1] in eos)
                status = "ok" if completed else "cap" if len(ids) >= DECODE_LIMIT else "failed"
                result.update(status=status, text=processor.tokenizer.decode(ids, skip_special_tokens=True) if completed else "",
                              output_token_ids=len(ids))
            except (OSError, RuntimeError, ValueError) as error:
                result.update(status="failed", text="", error_type=type(error).__name__)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=sink, flush=True)
    print(json.dumps({"decoded_scope": MODE, "prediction_count": len(selected), "sha256": checksum(output)}))


def score(args, spec):
    location, receipt = release(args.project, spec["releases"]["release20k"])
    reference = load_reference(args.project, location, spec["releases"]["release20k"]["sha256"], 512, 9)
    sources = by_id(row for row in rows(member(location, receipt, "assets.jsonl")) if row["split"] == "test")
    reports, groups = {}, {}
    for name, checkpoint, path, pin in args.predictions:
        if name in reports:
            raise ValueError("Every control and candidate must have its own name")
        predicted = by_id(rows(pinned(under(args.project, path), pin)))
        for key, row in predicted.items():
            source = sources[key]
            expected_mask = mask_parameters(source["pcm_sha256"], source["frames"], challenge=True)
            if row["checkpoint_sha256"] != checkpoint or row["mode"] != MODE or tuple(row["mask"]) != expected_mask:
                raise ValueError("Prediction arm used a different adapter or frequency challenge")
        groups[name], reports[name] = score_arm(reference, predicted)
    expected = {"base", "nomask_20k", "specaug_20k"}
    if set(reports) != expected:
        raise ValueError("Report all three arms and retain missing/failed examples")
    comparisons = [(name, paired(groups[name], groups["specaug_20k"], 2000)) for name in ("base", "nomask_20k")]
    print(json.dumps({"scope": MODE, "planned": len(reference), "speaker_groups": 9, "arms": reports,
                      "paired_against_candidate": dict(comparisons)}, allow_nan=False))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("predict", "score"))
    parser.add_argument("project", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--arm", choices=("base", "release20k"))
    parser.add_argument("--handoff", type=Path)
    parser.add_argument("--handoff-sha256")
    parser.add_argument("--accounting", type=Path)
    parser.add_argument("--accounting-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--predictions", nargs=4, action="append", metavar=("NAME", "CHECKPOINT_PIN", "PATH", "SHA256"))
    args = parser.parse_args()
    args.project = args.project.resolve(strict=True)
    spec = document(pinned(under(args.project, args.plan), args.plan_sha256))
    if args.phase == "score":
        if not args.predictions:
            parser.error("Bind immutable prediction arms and their checkpoint digests")
        return score(args, spec)
    if args.arm is None or args.output is None or not 0 <= args.shard < args.shards:
        parser.error("Provide a model arm, private output and exact shard")
    if args.arm == "release20k" and not all((args.handoff, args.handoff_sha256, args.accounting, args.accounting_sha256)):
        parser.error("Trained adapters need a completed numbered training handoff")
    return predict(args, spec)


if __name__ == "__main__":
    main()
