"""Check installed Whisper metadata and optionally run one real CPU feature transform."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

from audio_release_preflight import checksum, pinned, read_flac, read_wave, rows, under


def inspect_model(root):
    config = json.loads((root / "config.json").read_bytes())
    feature = json.loads((root / "preprocessor_config.json").read_bytes())
    if (config["model_type"], config["architectures"], feature["feature_extractor_type"]) != (
        "whisper", ["WhisperForConditionalGeneration"], "WhisperFeatureExtractor"
    ) or config["num_mel_bins"] != feature["feature_size"]:
        raise ValueError("Installed files do not declare a compatible Whisper ASR model and frontend")
    weights = root / "model.safetensors"
    size = weights.stat().st_size
    with weights.open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        if not 0 < header_size < min(16 * 1024 * 1024, size - 8):
            raise ValueError("Invalid bounded safetensors header length")
        header = stream.read(header_size)
    entries = json.loads(header)
    tensors = {key: value for key, value in entries.items() if key != "__metadata__"}
    cursor = 0
    for start, end in sorted(tensor["data_offsets"] for tensor in tensors.values()):
        if start != cursor or end <= start:
            raise ValueError("Weight tensor intervals do not cover a contiguous payload")
        cursor = end
    if cursor != size - header_size - 8 or not any(name.startswith("model.encoder.") for name in tensors) or not any(
        name.startswith("model.decoder.") for name in tensors
    ):
        raise ValueError("Whisper tensor groups or on-disk payload end do not close")
    return {"weight_bytes": size, "tensor_header_sha256": sha256(header).hexdigest(),
            "tensor_entries": len(tensors), "model_type": config["model_type"],
            "processor": feature["feature_extractor_type"], "sample_rate": feature["sampling_rate"],
            "mel_bins": feature["feature_size"], "weight_payload_read": False}


def check_cpu_processor(model, project, assets, expected_assets_sha):
    import numpy
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    item = next(row for row in rows(pinned(assets, expected_assets_sha)) if row["split"] == "train")
    audio = pinned(under(project, item["audio"]), item["sha256"])
    readers = {".wav": read_wave, ".flac": read_flac}
    _, rate, pcm, decoder = readers[audio.suffix.lower()](audio, item)
    if sha256(pcm).hexdigest() != item["pcm_sha256"]:
        raise ValueError("Reference PCM bytes differ")
    data = numpy.frombuffer(pcm, dtype="<i2").astype(numpy.float32) / 32768.0
    processor = WhisperProcessor.from_pretrained(model, local_files_only=True)
    transformed = processor(data, sampling_rate=rate, return_tensors="np")
    features = transformed.input_features
    if (features.ndim != 3 or features.shape[0] != 1 or features.shape[1] != processor.feature_extractor.feature_size
            or not numpy.isfinite(features).all()):
        raise ValueError("Real audio produced invalid Whisper features")
    return {"features_shape": list(features.shape), "raw_frames": len(data), "decoder": decoder,
            "processor_class": type(processor).__name__, "model_class_imported": WhisperForConditionalGeneration.__name__,
            "weights_loaded": False}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--processor-sha256", required=True)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--assets-sha256")
    args = parser.parse_args()
    model = args.model.resolve(strict=True)
    pinned(model / "config.json", args.config_sha256)
    pinned(model / "preprocessor_config.json", args.processor_sha256)
    proof = inspect_model(model)
    if any((args.project, args.assets, args.assets_sha256)):
        if not all((args.project, args.assets, args.assets_sha256)):
            parser.error("The CPU processor check requires project, assets and assets SHA-256")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        project = args.project.resolve(strict=True)
        proof["cpu_processor"] = check_cpu_processor(model, project, under(project, args.assets), args.assets_sha256)
    print(json.dumps(proof, ensure_ascii=False))


if __name__ == "__main__":
    main()
