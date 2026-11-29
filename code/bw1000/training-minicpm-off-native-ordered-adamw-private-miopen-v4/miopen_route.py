"""Exact private MIOpen configuration mount check. No runtime library imports."""
import json
import os
from pathlib import Path
import re
import stat
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cache_route
import mount_observation
import private_lock

CONFIG = Path("/public/home/aclsylqidf/.config/miopen")
LOCK = "miopen-lockfiles"
NAMESPACE = "training-minicpm-off-order2-miopen-"
ORIGINAL_LOG = "3f1fbfdbcb7bf5f4189b9be05e655eeccf830b0449e719dce6b98379c4dbcacd"


def need(ok, code):
    if not ok:
        raise ValueError(code)


def mount_state(alias, view, same_home=True):
    cache_route.check_environment(os.environ)
    if same_home:
        need(os.environ.get("HOME") == str(CONFIG.parent.parent)
             and os.environ.get("XDG_CONFIG_HOME") in (None, "", str(CONFIG.parent)),
             "EXACT_ORIGINAL_HOME_AND_CONFIG_SELECTOR")
    need(os.environ.get("MIOPEN_USER_DB_PATH") in (None, "")
         and os.environ.get("MIOPEN_CUSTOM_CACHE_DIR") in (None, ""),
         "NO_UNQUALIFIED_MIOPEN_SELECTOR_CHANGE")
    before = {}
    for name, path in (("configuration", CONFIG), ("lock", CONFIG / LOCK)):
        row = mount_observation.observe(path)
        wanted = cache_route.directory(alias if name == "configuration" else alias / LOCK)
        need(row["metadata_status"] == "RECORDED" and row["object_type"] == "DIRECTORY"
             and row["same_before_open_after_dev_inode"] and row["three_reads"] == ["RW", "RW", "RW"]
             and row["dev_inode"] == list(wanted) and row["owner"] == os.getuid()
             and row["permissions"] == 0o700, "EXACT_PRIVATE_RW_MIOPEN_FD_ALIAS")
        before[name] = row
    need(before["configuration"]["at_exact_point"] is True
         and before["lock"]["mount_id"] == before["configuration"]["mount_id"]
         and {path.name for path in CONFIG.iterdir()} == {LOCK} and not any((CONFIG / LOCK).iterdir()),
         "EXACT_NEW_CONFIGURATION_SUBTREE_ONLY_AND_EMPTY_LOCK")
    for name, location in cache_route.BINDINGS:
        path = Path(location)
        need(cache_route.directory(path) == cache_route.directory(alias.parent / name)
             and not (os.statvfs(path).f_flag & os.ST_RDONLY), "EXACT_UNCHANGED_TMP_AND_VAR_TMP")
    need(not os.path.lexists(cache_route.CACHE) and os.statvfs(view).f_flag & os.ST_RDONLY,
         "EXACT_UNCHANGED_COLD_HF_CACHE_AND_READONLY_VIEW")
    with view.open("rb") as stream:
        raw = stream.read((2 << 20) + 1)
    need(len(raw) <= 2 << 20 and raw.count(b"\n") == 800
         and mount_observation.hash_text(raw.decode("utf-8")) == cache_route.VIEW_SHA256,
         "EXACT_ORIGINAL_READONLY_800_ROWS")
    return before


def main(mode, root, request, view):
    need(re.fullmatch(r"[0-9a-f]{32}", request), "EXACT_MIOPEN_SCOPE")
    if mode == "probe":
        need(root.name == "miopen-off-order2-zero-gres-" + request
             and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)") and os.environ.get("SLURM_GPUS_ON_NODE") in ("0", "", None)
             and all(os.environ.get(k) == "-1" for k in ("ROCR_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES")),
             "EXACT_DISPOSABLE_ZERO_GRES_SCOPE")
    else:
        need(mode == "native" and root.name == NAMESPACE + request[:12], "EXACT_FRESH_NATIVE_MIOPEN_SCOPE")
    if mode == "native":
        need(view == root / "view/training800.jsonl", "EXACT_NATIVE_FROZEN_VIEW_ALIAS")
    alias = root / "native-scratch/miopen"
    report = dict(request=request, mode=mode, original_native_log_SHA256=ORIGINAL_LOG, passed=False,
                  native_convolution_executed=False)
    try:
        report["mounts_before"] = mount_state(alias, view)
        if mode == "probe":
            report["flock"] = {}
            private_lock.execute(CONFIG / LOCK, report["mounts_before"]["lock"]["dev_inode"], request,
                                 time.time() + 30, report["flock"])
            report["mounts_after"] = mount_state(alias, view)
            need(report["mounts_after"] == report["mounts_before"], "EXACT_SAME_PRIVATE_MOUNT_AFTER_LOCK")
        report["passed"] = True
    except (OSError, ValueError, KeyError) as exc:
        report["failure"] = {"type": type(exc).__name__, "message_SHA256": mount_observation.hash_text(str(exc))}
    name = "miopen-zero-gres-qualification.json" if mode == "probe" else "native-miopen-mount.json"
    with os.fdopen(os.open(root / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as out:
        json.dump(report, out, sort_keys=True)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])))
