"""Deterministic frequency masking on the verified Whisper log-Mel input."""

from hashlib import sha256
import re


BINS = 128
FRAME_HOP = 160
MAX_SIGNAL_SAMPLES = 480_000
POLICY = "frequency-mask-mean-v1"


def mask_parameters(pcm_sha256, signal_samples, *, challenge=False):
    """Return (first frequency bin, width, active time frames) without mutating RNG state."""
    if not re.fullmatch(r"[0-9a-f]{64}", pcm_sha256):
        raise ValueError("Expected a verified decoded PCM digest")
    if type(signal_samples) is not int or not 0 < signal_samples <= MAX_SIGNAL_SAMPLES:
        raise ValueError("The valid speech frame count is outside the Whisper input")
    active = (signal_samples + FRAME_HOP - 1) // FRAME_HOP
    salt = b"fs24-challenge-v1" if challenge else b"fs16-train-v1"
    seed = sha256(salt + bytes.fromhex(pcm_sha256)).digest()
    if challenge:
        width = 24
    else:
        width = 1 + seed[1] % 16 if seed[0] % 4 else 0
    first = int.from_bytes(seed[2:6], "big") % (BINS + 1 - width) if width else 0
    return first, width, active


def apply(features, spec):
    """Mask only live, unpadded frames; preserve the caller's input and output geometry."""
    first, width, active = spec
    if (tuple(features.shape) != (1, BINS, MAX_SIGNAL_SAMPLES // FRAME_HOP)
            or not 0 < active <= features.shape[-1] or not 0 <= first <= first + width <= BINS):
        raise ValueError("Frequency mask geometry exceeds the native feature tensor")
    if width == 0:
        return features
    masked = features.clone()
    masked[:, first:first + width, :active] = features[:, :, :active].mean()
    return masked


def train_encoder(original):
    """Decorate the existing decode/PCM/token checks without moving or altering labels."""
    def encode(project, processor, source, sample):
        features, labels, evidence = original(project, processor, source, sample)
        spec = mask_parameters(evidence["pcm_sha256"], evidence["frames"])
        masked = apply(features, spec)
        first, width, active = spec
        after = sha256(masked.contiguous().numpy().tobytes()).hexdigest() if width else evidence["features_sha256"]
        return masked, labels, {**evidence, "augmentation": {
            "policy": POLICY, "start_bin": first, "masked_bins": width, "active_frames": active,
            "augmented_features_sha256": after,
        }}

    return encode
