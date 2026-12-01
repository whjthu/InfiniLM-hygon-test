"""Qualify request-private cache mounts before the native worker imports Swift."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys

CACHE = "/tmp/cp3-cache"
ENV = dict(TMPDIR="/tmp", TMP="/tmp", TEMP="/tmp", HF_HOME=CACHE + "/hf",
           HF_DATASETS_CACHE=CACHE + "/datasets", HF_HUB_CACHE=CACHE + "/hub",
           HF_MODULES_CACHE=CACHE + "/modules", XDG_CACHE_HOME=CACHE + "/xdg",
           MODELSCOPE_CACHE=CACHE + "/modelscope", HF_DATASETS_OFFLINE="1")
BINDINGS = (("tmp", "/tmp"), ("var-tmp", "/var/tmp"))
VIEW_SHA256 = "72db4dc77d892ef035e51717993c72b843abab655570f29f1131f565e3e4281b"
PROOF_5514 = "54729df8e07aa4fc7671599368110f0cdb93daadf3b5cc8aac9a7b3a8216c9a2"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_environment(env):
    need(all(env.get(key) == val for key, val in ENV.items()), "EXACT_5514_PRIVATE_CACHE_ENV")
    for alias, primary in (("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"), ("TRANSFORMERS_CACHE", "HF_HUB_CACHE")):
        need(alias not in env or env[alias] == ENV[primary], "NO_AMBIENT_SHARED_HF_CACHE_OVERRIDE")


def directory(path):
    st = path.lstat()
    need(path.resolve(strict=True) == path and stat.S_ISDIR(st.st_mode)
         and st.st_uid == os.getuid() and stat.S_IMODE(st.st_mode) == 0o700, "EXACT_REQUEST_PRIVATE_0700_SCRATCH")
    return st.st_dev, st.st_ino


def guest(run, request):
    need(re.fullmatch("[0-9a-f]{32}", request) and run.name == "training-minicpm-off-order2-miopen-" + request[:12],
         "EXACT_FRESH_CACHE_SCOPE")
    check_environment(os.environ)
    expected_ro = (run / "framework", run / "src", run / "view" / "training800.jsonl")
    need(all(os.statvfs(path).f_flag & os.ST_RDONLY for path in expected_ro), "SOURCE_FRAMEWORK_AND_VIEW_RO")
    with expected_ro[2].open("rb") as stream:
        view = stream.read((2 << 20) + 1)
    need(len(view) <= 2 << 20 and view.count(b"\n") == 800 and sha256(view).hexdigest() == VIEW_SHA256,
         "EXACT_ORIGINAL_5514_TRAINING800_READ_ONLY_VIEW")
    physical = {}
    for name, location in BINDINGS:
        guest_path = Path(location)
        stamp = directory(guest_path)
        need(stamp == directory(run / "native-scratch" / name)
             and not (os.statvfs(guest_path).f_flag & os.ST_RDONLY), "EXACT_PRIVATE_WRITABLE_SCRATCH_BIND")
        physical[name] = {"dev": stamp[0], "inode": stamp[1]}
    need(len({row["inode"] for row in physical.values()}) == 2 and not os.path.lexists(CACHE),
         "TWO_DISTINCT_COLD_SCRATCH_AND_HF_CACHE")
    value = {"request": request, "private_scratch": physical, "configuration_env_keys": sorted(ENV),
             "dataset_source_readonly": True, "dataset_SHA256": VIEW_SHA256, "loaded_rows_in_this_probe": 0,
             "cold_cache": True, "prior_actual_5514_archive_SHA256": PROOF_5514}
    fd = os.open(run / "native-cache-route.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())


if __name__ == "__main__":
    guest(Path(sys.argv[1]), sys.argv[2])
