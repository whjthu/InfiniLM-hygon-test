"""Exclusive request-private cache directories shared by the CPU proof and GPU worker."""
from hashlib import sha256
from pathlib import Path
import os
import stat
import sys

CACHE_MAP = {
    "MODELSCOPE_CACHE": "ms",
    "HF_HOME": "hf",
    "HF_HUB_CACHE": "hub",
    "HUGGINGFACE_HUB_CACHE": "hub",
    "HF_DATASETS_CACHE": "ds",
    "HF_DATASETS_DOWNLOADED_DATASETS_PATH": "dl",
    "HF_MODULES_CACHE": "mod",
    "HF_ASSETS_CACHE": "assets",
    "XDG_CACHE_HOME": "xdg",
}
IMPORTS = {"swift", "modelscope", "datasets", "huggingface_hub", "transformers"}


def need(ok, code):
    if not ok:
        raise ValueError(code)


def identity(path):
    row = path.lstat()
    need(path.resolve(strict=True) == path and stat.S_ISDIR(row.st_mode) and stat.S_IMODE(row.st_mode) == 0o700
         and (os.name == "nt" or row.st_uid == os.geteuid()), "EXACT_OWNED_0700_CACHE_DIRECTORY")
    return dict(device=row.st_dev, inode=row.st_ino, mode=stat.S_IMODE(row.st_mode),
                path_SHA256=sha256(os.fsencode(str(path))).hexdigest())


def configure(scratch, env):
    need(not IMPORTS.intersection(name.split(".", 1)[0] for name in sys.modules), "CACHE_BEFORE_ANY_PROVIDER_IMPORT")
    identity(scratch)
    root = scratch / "c"
    root.mkdir(mode=0o700)
    rows = {}
    for name in sorted(set(CACHE_MAP.values())):
        child = root / name
        child.mkdir(mode=0o700)
        rows[name] = identity(child)
    variables = {key: str(root / name) for key, name in CACHE_MAP.items()}
    variables.update(TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch))
    # Prevent the original launch environment from reasserting a stale legacy hub path.
    result = dict(env, **variables)
    for key in ("TRANSFORMERS_CACHE", "PYTORCH_TRANSFORMERS_CACHE", "PYTORCH_PRETRAINED_BERT_CACHE"):
        result.pop(key, None)
    return result, dict(scratch=identity(scratch), cache_root=identity(root), directories=rows,
                        environment_keys=sorted(variables), scratch_initially_cold=True)
