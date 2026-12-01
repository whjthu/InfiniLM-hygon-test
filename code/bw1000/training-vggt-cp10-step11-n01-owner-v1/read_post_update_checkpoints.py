"""Read the two .6944 CP11 files written before the timing-summary exception."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from types import SimpleNamespace

from experiment import RATES, need, project, row_gate
from worker import backend_runtime, readonly


REQUEST = "60a3d796d7e34b709c2f662a8d26d2c2"
ORIGINAL_GPU = "1103606.6944"
ROOT = Path("/readback")
TAPES = {
    "native": "8b33e36e6308194c252816ebae7c544b8db21b159e164acee51acd253bbbf142",
    "half": "43831d948e4f73803a121d31e126c30b9baae0a5628f61efd7ff664d4f80b38e",
}
BYTES = 2594191443


def identity(st):
    return st.st_dev, st.st_ino, st.st_uid, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def pinned_payload(path, torch):
    readonly(path)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), "rb") as stream:
        before = os.fstat(stream.fileno())
        need(stat.S_ISREG(before.st_mode) and before.st_uid == os.geteuid() and before.st_size == BYTES
             and os.fstatvfs(stream.fileno()).f_flag & os.ST_RDONLY, "EXACT_READONLY_OWNED_CHECKPOINT")
        digest = sha256()
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
        need(stream.tell() == BYTES and identity(before) == identity(os.fstat(stream.fileno())),
             "CHECKPOINT_STABLE_DURING_HASH")
        stream.seek(0)
        payload = torch.load(stream, map_location="cpu", weights_only=False)
        need(identity(before) == identity(os.fstat(stream.fileno())) == identity(path.lstat()),
             "SAME_CHECKPOINT_AFTER_READ")
        return payload, digest.hexdigest()


def inspect(arm, backend, torch):
    directory = ROOT / arm / "train"
    readonly(directory)
    tape = directory / "steps.ndjson"
    readonly(tape)
    with tape.open("rb") as stream:
        raw = stream.read(2049)
    need(0 < len(raw) <= 2048 and sha256(raw).hexdigest() == TAPES[arm], "EXACT_ORIGINAL_STEP_TAPE")
    row, = raw.splitlines()
    row = json.loads(row)
    row_gate(row, arm)
    payload, digest = pinned_payload(directory / "checkpoint-11.pt", torch)
    summary = project(backend, payload, 11)
    backend._vggt_validate_rng(payload["rng"], torch, [0], native=False)
    camera_head = payload["state"]["camera_head"]
    need(backend._module_sha(SimpleNamespace(state_dict=lambda: camera_head)) == row["head_after_SHA256"],
         "CAMERA_HEAD_MUST_MATCH_THE_REAL_UPDATED_WEIGHTS")
    return dict(arm=arm, checkpoint_SHA256=digest, bytes=BYTES, state=summary,
                loss=row["loss"], grad_norm=row["grad_norm"], input_SHA256=row["input_SHA256"],
                head_before_SHA256=row["head_before_SHA256"], head_after_SHA256=row["head_after_SHA256"])


def main():
    parent = os.environ.get("SLURM_JOB_ID")
    index = os.environ.get("SLURM_STEP_ID", "")
    need(parent == "1103606" and index.isdecimal() and not os.environ.get("SLURM_STEP_GPUS")
         and re.search(rf"/job_{parent}(?:\.scope)?/step_{index}(?:\.scope)?(?:/|$)",
                       Path("/proc/self/cgroup").read_text(), re.MULTILINE)
         and all(os.environ.get(key) == "" for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")),
         "EXACT_CURRENT_ZERO_DCU_READER")
    torch, backend = backend_runtime()
    torch.set_num_threads(4)
    need(torch.cuda.device_count() == 0 and not torch.cuda.is_initialized(), "ZERO_VISIBLE_DCU")
    result = {arm: inspect(arm, backend, torch) for arm in RATES}
    a, b = result.values()
    need(a["input_SHA256"] == b["input_SHA256"] and a["head_before_SHA256"] == b["head_before_SHA256"]
         and a["head_after_SHA256"] != b["head_after_SHA256"], "SAME_INPUT_DISTINCT_UPDATES")
    print(json.dumps(dict(request=REQUEST, original_gpu=ORIGINAL_GPU, reader=parent + "." + index,
                          zero_dcu=True, independent_checkpoints=2, arms=result), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
