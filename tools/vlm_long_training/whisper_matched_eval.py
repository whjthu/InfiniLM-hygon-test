"""Run isolated Whisper decoding and join immutable prediction shards for WER."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from audio_release_preflight import checksum, pinned, read_flac, rows, under
from score_whisper_asr import arm as score_arm, by_id, paired, tokens
from whisper_audio_ddp8 import verify_model_files
from whisper_matched_sampler import ARMS, UPDATES, document, member, release


DECODE_LIMIT = 256


def evaluation_inputs(project, spec, split):
    folder, doc = release(project, spec["releases"]["release20k"])
    name = f"{split}.jsonl"
    if doc["outputs"][name]["sha256"] != spec["holdouts"][name]:
        raise ValueError("Evaluation inputs differ from the registered common holdout")
    source = list(rows(member(folder, doc, name)))
    planned = by_id(source)
    evidence = by_id(row for row in rows(member(folder, doc, "assets.jsonl")) if row["split"] == split)
    if planned.keys() != evidence.keys() or len(planned) != 512 or len(
        {value["speaker_group"] for value in evidence.values()}
    ) != 9:
        raise ValueError("Expected all 512 frozen utterances and nine speakers")
    roles = ["user"] if split == "test" else ["user", "assistant"]
    for value in source:
        if value["audios"] != [evidence[value["id"]]["audio"]] or [
            message["role"] for message in value["messages"]
        ] != roles:
            raise ValueError("Evaluation holdout does not resolve to the advertised source")
    return source, evidence


def bind_adapter(args, spec):
    if args.arm == "base":
        return None, spec["model_assets"]["model.safetensors"]["sha256"]
    handoff = document(pinned(under(args.project, args.handoff), args.handoff_sha256))
    if (handoff["arm"] != args.arm or handoff["global_step"] != UPDATES or
            handoff["plan_sha256"] != args.plan_sha256 or handoff["release_sha256"] !=
            spec["releases"][args.arm]["sha256"] or handoff["dev_inputs_sha256"] !=
            spec["holdouts"]["dev.jsonl"] or handoff["blind_inputs_sha256"] != spec["holdouts"]["test.jsonl"]):
        raise ValueError("Evaluation handoff belongs to a different model or workload")
    accounting = document(pinned(under(args.project, args.accounting), args.accounting_sha256))["accounting"]
    matches = [line.split("|") for line in accounting if line.startswith(handoff["step"] + "|")]
    if len(matches) != 1 or matches[0][1:3] != ["COMPLETED", "0:0"]:
        raise ValueError("Exact original training step must be independently confirmed successful")
    checkpoint = under(args.project, handoff["checkpoint"])
    progress = document(pinned(checkpoint / "progress.json", handoff["progress_sha256"]))
    receipt = document(pinned(checkpoint / "receipt.json", progress["checkpoint_receipt_sha256"]))
    if (progress["step"] != UPDATES or progress["arm"] != args.arm or
            progress["slurm_step"] != handoff["step"] or progress["plan_sha256"] != args.plan_sha256):
        raise ValueError("Final checkpoint does not bind the completed training plan")
    for name, expected in receipt["adapter_files"].items():
        pinned(checkpoint / "adapter" / name, expected)
    return checkpoint / "adapter", receipt["adapter_files"]["adapter_model.safetensors"]


def predict(args, spec, planned, evidence):
    import numpy
    import torch
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if torch.version.hip != spec["hip"] or torch.cuda.device_count() != 1:
        raise ValueError("Prediction process needs one visible DCU and the pinned HIP runtime")
    adapter, checkpoint = bind_adapter(args, spec)
    root = verify_model_files(spec)
    processor = WhisperProcessor.from_pretrained(root, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        root, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    out = (args.project / args.output).resolve()
    if not out.is_relative_to(args.project):
        raise ValueError("Use a private shared project output for predictions")
    selected = planned[args.shard::args.shards]
    with out.open("x", encoding="utf-8", newline="\n") as sink:
        for row in selected:
            key = row["id"]
            asset = evidence[key]
            record = {"id": key, "pcm_sha256": asset["pcm_sha256"], "arm": args.arm, "split": args.split,
                      "checkpoint_sha256": checkpoint}
            try:
                audio = pinned(under(args.project, asset["audio"]), asset["sha256"])
                frames, rate, pcm, _ = read_flac(audio, asset)
                if rate != 16000 or frames > 480000 or sha256(pcm).hexdigest() != asset["pcm_sha256"]:
                    raise ValueError("Audio window or decoded PCM differs")
                raw = numpy.frombuffer(pcm, dtype="<i2").astype(numpy.float32) / 32768.0
                features = processor(raw, sampling_rate=rate, return_tensors="pt").input_features
                if tuple(features.shape) != (1, 128, 3000) or not torch.isfinite(features).all():
                    raise ValueError("Unexpected evaluation features")
                with torch.inference_mode():
                    ids = model.generate(input_features=features.cuda().to(torch.bfloat16), language="english",
                        task="transcribe", return_timestamps=False, max_new_tokens=DECODE_LIMIT,
                        do_sample=False, num_beams=1, return_dict_in_generate=True).sequences[0].tolist()
                if ids and ids[-1] in eos:
                    record.update(status="ok", text=processor.tokenizer.decode(ids, skip_special_tokens=True))
                else:
                    record.update(status="cap" if len(ids) >= DECODE_LIMIT else "failed", text="")
                record["output_token_ids"] = len(ids)
            except (OSError, RuntimeError, ValueError) as error:
                record.update(status="failed", text="", error_type=type(error).__name__)
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=sink, flush=True)
    print(json.dumps({"predicted": len(selected), "sha256": checksum(out)}, allow_nan=False))


def merged(args, planned, evidence):
    values = []
    for path, pin in args.part:
        values.extend(rows(pinned(under(args.project, path), pin)))
    found = by_id(values)
    expected = {row["id"] for row in planned}
    if set(found) - expected or not values:
        raise ValueError("Prediction shards contain unknown input IDs or no execution evidence")
    checkpoints = {row["checkpoint_sha256"] for row in values}
    if len(checkpoints) != 1 or any(row["arm"] != args.arm or row["split"] != args.split or
            row["pcm_sha256"] != evidence[key]["pcm_sha256"] for key, row in found.items()):
        raise ValueError("Prediction shard identities differ")
    pin, = checkpoints
    missing = 0
    for item in planned:
        key = item["id"]
        if key not in found:
            missing += 1
            found[key] = {"id": key, "pcm_sha256": evidence[key]["pcm_sha256"], "arm": args.arm,
                          "split": args.split, "checkpoint_sha256": pin, "status": "missing", "text": ""}
    out = (args.project / args.output).resolve()
    if not out.is_relative_to(args.project):
        raise ValueError("Use private shared project output")
    with out.open("x", encoding="utf-8", newline="\n") as sink:
        for item in planned:
            print(json.dumps(found[item["id"]], ensure_ascii=False, allow_nan=False), file=sink)
    print(json.dumps({"planned": len(planned), "missing": missing, "sha256": checksum(out)}, allow_nan=False))


def development(args, planned, evidence):
    reference = {row["id"]: (tokens(row["messages"][1]["content"]), evidence[row["id"]]["speaker_group"],
                            evidence[row["id"]]["pcm_sha256"]) for row in planned}
    if any(not item[0] for item in reference.values()):
        raise ValueError("Empty development reference")
    reports = {}
    for name, filename, pin in args.predictions:
        if name in reports:
            raise ValueError("Duplicated scoring arm")
        hypotheses = by_id(rows(pinned(under(args.project, filename), pin)))
        if any(row["arm"] != name or row["split"] != "dev" for row in hypotheses.values()):
            raise ValueError("Wrong development prediction scope")
        reports[name] = score_arm(reference, hypotheses)
    pairs = [{"baseline": a, "candidate": b, "delta": paired(reports[a][0], reports[b][0], 2000)}
             for a, b in args.compare]
    print(json.dumps({"split": "dev", "planned": len(reference), "speaker_groups": 9,
                      "arms": {name: value[1] for name, value in reports.items()}, "paired": pairs}, allow_nan=False))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("predict", "merge", "score-dev"))
    parser.add_argument("project", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--arm", choices=("base", *ARMS))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    for name in ("handoff", "accounting"):
        parser.add_argument("--" + name, type=Path)
        parser.add_argument("--" + name + "-sha256")
    parser.add_argument("--part", action="append", nargs=2, default=[])
    parser.add_argument("--predictions", action="append", nargs=3, default=[])
    parser.add_argument("--compare", action="append", nargs=2, default=[])
    args = parser.parse_args()
    args.project = args.project.resolve(strict=True)
    spec = document(pinned(under(args.project, args.plan), args.plan_sha256))
    planned, evidence = evaluation_inputs(args.project, spec, args.split)
    if args.phase == "score-dev":
        if args.split != "dev" or not args.predictions or not args.compare:
            parser.error("Explicit development predictions and comparisons required")
        return development(args, planned, evidence)
    if args.arm is None or args.output is None:
        parser.error("Prediction and merge need an arm and private output path")
    if args.phase == "merge":
        return merged(args, planned, evidence)
    if not 0 <= args.shard < args.shards <= len(planned):
        parser.error("Shard outside the evaluation denominator")
    if args.arm != "base" and not all((args.handoff, args.handoff_sha256, args.accounting, args.accounting_sha256)):
        parser.error("Candidate inference needs a sealed handoff and exact terminal accounting")
    predict(args, spec, planned, evidence)


if __name__ == "__main__":
    main()
