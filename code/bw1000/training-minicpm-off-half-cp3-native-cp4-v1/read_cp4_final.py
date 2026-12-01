"""Independently deserialize all three new checkpoints in a zero-DCU step."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import socket
import sys

from resume_binding import require


ANCILLARY = {"README.md", "additional_config.json", "training_args.bin"}


def readback(run, scope_sha):
    scope_raw = (run / "off-scope.json").read_bytes()
    require(sha256(scope_raw).hexdigest() == scope_sha, "Unexpected resume source scope")
    scope = json.loads(scope_raw)
    step = os.environ.get("SLURM_STEP_ID", "")
    require(run.resolve(strict=True) == run and run.name == scope["label"]
            and os.statvfs(run).f_flag & os.ST_RDONLY
            and os.environ.get("SLURM_JOB_ID") == scope["parent"] and step.isdecimal()
            and socket.gethostname().split(".")[0] == scope["node"]
            and any(f"/job_{scope['parent']}/step_{step}/" in line + "/"
                    for line in Path("/proc/self/cgroup").read_text().splitlines())
            and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
            and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0")
            and all(os.environ.get(name) == "-1" for name in (
                "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")),
            "Independent MiniCPM reload requires the exact read-only zero-DCU Slurm step")
    sys.path[:0] = [str(run / part) for part in ("target-worker", "framework", "src")]
    import step4_binding as step4
    from worker import file_pin, read
    from resume_runtime import outcome

    require(scope["request"] == step4.REQUEST, "EXACT_NEW_CP4_READBACK_SCOPE")
    owner = read(run / "training-outcome.json")
    require(owner["completed"] is owner["clean_post"] is True and owner["request"] == scope["request"],
            "The actual GPU run and its postflight must have succeeded")
    native = outcome(run, scope["request"], read, file_pin)
    require(native == read(run / 'off-cp4-native-after-half-cp3.json'), "Archived and recalculated rank evidence differs")
    ranks = [read(run / "resumed/train/minicpm-usgs-witness" / f"rank-{r:02d}" / "result.json")
             for r in range(8)]

    import torch

    def deny(*_args, **_kwargs):
        raise PermissionError("MiniCPM CPU reload does not initialize devices")

    torch.cuda._lazy_init = deny
    torch.cuda.set_rng_state = torch.cuda.set_rng_state_all = deny
    from vlm.runtime.resume_witness import pinned_checkpoint

    verified = []
    for checkpoint_step in (4,):
        inventory = run / f"resumed-checkpoint-{checkpoint_step}-files.json"
        require(file_pin(inventory) == native["checkpoint_inventories"][str(checkpoint_step)],
                "The checkpoint inventory changed before readback")
        members = read(inventory)["files"]
        ckpt = run / "resumed/train" / f"checkpoint-{checkpoint_step}"
        require(len(members) == 14 and not set(members) & set(ANCILLARY)
                and {path.name for path in ckpt.iterdir()} == set(members) | set(ANCILLARY),
                "Checkpoint member set differs")
        require(set(native["ancillary"]) == ANCILLARY and all(file_pin(ckpt / name, 1 << 20) ==
                    native["ancillary"][name] for name in ANCILLARY),
                "Native checkpoint ancillary files changed")
        data = pinned_checkpoint(ckpt, members, 8)
        states = [rank["steps"][0]["state"] for rank in ranks]
        require(data["state"]["global_step"] == checkpoint_step and data["state"]["max_steps"] == 25
                and data["state"]["epoch"] == checkpoint_step / 25 and len(data["RNG"]) == 8
                and all(all(state[key] == data[key] for key in ("adapter", "optimizer", "scheduler"))
                        for state in states), "Checkpoint payload differs from the observed native state")
        for rank in range(8):
            rng_path = run / step4.WITNESS_DIR / f"rank-{rank:02d}/checkpoint-4-rng.json"
            require(read(rng_path)["fingerprint"] == data["RNG"][rank], "EXACT_SAVED_CP4_RANK_RNG")
        from vlm.runtime.resume_witness import safe_globals
        import io
        def load_cpu(name):
            require(file_pin(ckpt / name, 256 << 20) == members[name], "EXACT_CP4_STATE_MEMBER_PIN")
            raw = (ckpt / name).read_bytes()
            require(len(raw) == members[name]["bytes"] and sha256(raw).hexdigest() == members[name]["SHA256"],
                    "EXACT_SAME_CP4_CPU_LOAD_BYTES")
            with safe_globals():
                return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        opt, sched = load_cpu("optimizer.pt"), load_cpu("scheduler.pt")
        group, = opt["param_groups"]
        step4.schedule(sched, group, 4)
        require(len(group["params"]) == len(opt["state"]) == 372 and set(group["params"]) == set(opt["state"])
                and all(slot["step"].device.type == "cpu" and slot["step"].item() == 4 and
                        all(t.device.type == "cpu" and bool(torch.isfinite(t).all())
                            for t in (slot["exp_avg"], slot["exp_avg_sq"])) for slot in opt["state"].values()),
                "EXACT_CP4_CPU_ADAMW372_FINITE_MOMENTS")
        require(all(file_pin(ckpt / name, 256 << 20) == item for name, item in members.items())
                and all(file_pin(ckpt / name, 1 << 20) == item for name, item in native["ancillary"].items()),
                "EXACT_POST_RELOAD_ALL_17_CP4_BYTES")
        verified.append(dict(global_step=checkpoint_step, inventoried_files=len(members), ancillary_files_hashed=3, rng_states=8,
                             file_pin=file_pin(inventory)))
    require(not torch.cuda.is_initialized(), "Unexpected device initialization during CPU readback")
    return dict(request=scope["request"], actual_step=scope["parent"] + "." + step, actual_DCU=0,
                source_GPU=owner["phases"]["gpu"]["row"][0], source_post=owner["phases"]["post"]["row"][0],
                verified=verified, paired_recovery_complete=False, heldout_complete=False, passed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--scope-sha", required=True)
    args = parser.parse_args()

    def expired(*_args):
        raise TimeoutError("MiniCPM independent checkpoint readback expired")

    signal.signal(signal.SIGALRM, expired)
    signal.alarm(150)
    try:
        print(json.dumps(readback(args.run, args.scope_sha), sort_keys=True, allow_nan=False))
    finally:
        signal.alarm(0)
