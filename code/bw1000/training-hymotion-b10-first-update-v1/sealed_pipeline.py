"""Load the original publisher checkpoint without changing project checkpoint serialization."""
from hashlib import sha256
import os
from pathlib import Path


BASE_BYTES = 4171703514
BASE_SHA = "4fa91c6085f30c49bccda150b28d6c8d0887dc07e6d5d4ec0055482732635f10"
CONDITIONING = {
    "null_vtxt_feat", "null_ctxt_input",
    "special_game_vtxt_feat", "special_game_ctxt_feat",
}
PREFIX = "motion_transformer."


def identity(path):
    s = path.lstat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def load_publisher_pipeline(pipeline, checkpoint_path, torch):
    """Keep the original pipeline targets and permit asset-backed buffers to be absent."""
    path = Path(checkpoint_path)
    before = identity(path)
    if (path.resolve(strict=True) != path or not path.is_file() or before[2] != BASE_BYTES
            or not os.statvfs(path).f_flag & os.ST_RDONLY):
        raise ValueError("EXACT_OFFICIAL_BASE_REQUIRED")
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != BASE_SHA or identity(path) != before:
        raise ValueError("OFFICIAL_BASE_SHA256_MISMATCH")
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict) or not all(isinstance(key, str) for key in state):
        raise ValueError("PUBLISHER_MODEL_STATE_REQUIRED")
    model_keys = {PREFIX + key for key in pipeline.motion_transformer.state_dict()}
    expected = pipeline.state_dict()
    if ({key for key in state if key.startswith(PREFIX)} != model_keys or len(model_keys) != 422
            or not CONDITIONING <= state.keys() or not state.keys() <= expected.keys()):
        raise ValueError("PUBLISHER_PIPELINE_STATE_KEYS_DIFFER")
    for key, tensor in state.items():
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                or tensor.layout != torch.strided or tensor.shape != expected[key].shape):
            raise ValueError("PUBLISHER_PIPELINE_TENSOR_DIFFERS")
    loaded = pipeline.load_state_dict(state, strict=False)
    if (loaded.unexpected_keys or set(loaded.missing_keys) != expected.keys() - state.keys()
            or any(key not in {"mean", "std"} and not key.startswith("body_model.")
                   for key in loaded.missing_keys)
            or identity(path) != before):
        raise ValueError("PUBLISHER_PIPELINE_LOAD_OR_ASSET_MISMATCH")
    pipeline.load_in_demo(str(path), build_text_encoder=False, allow_empty_ckpt=True)
