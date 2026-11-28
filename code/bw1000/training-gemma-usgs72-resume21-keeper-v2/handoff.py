"""Bind one exact synthetic-holder handoff to the staged Gemma diagnostic."""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys
import time


R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
RESULTS = R / "results"
HOST = "/usr/local/python3.12/bin/python3"
HERE = Path(__file__).resolve().parent
NODE, PARENT = "f13r1n12", "1103606"
HOLDER, ORIGINAL = "1103606.5291", "0724dc6026f18d6401b960fce2ff73ba"
SNAPSHOT = "98b45c22130c1e39a14ebb7393d85f2a763ffc2417de35a4f57fa303f3f05b8a"
RELEASE = "0cac314f5f38d159d37c4e51b46628afccf975c7c5c75c6e0b18dd62bc8fd02b"
WORKER = "729dbd4c2f639c36d86debc78f5ca2d82946a615822c3fa82af92d743e2316b1"
EXPECTED = "9c59097558483560779b9d00449daad276689f02aff4b6e1496552dd72e336cf"
STAGE_ID = "8e44410c8bd443aeb1a6062dd0607cb7"
LABEL = "gemma-usgs72-resume21-" + STAGE_ID[:12]
PORT = 49327
BASE = HERE / "base"
SHARED = RESULTS / ".training80-dcu-standby.lock"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, pin=None):
    info = path.lstat()
    need(stat.S_ISREG(info.st_mode) and path.resolve(strict=True) == path and 0 < info.st_size <= 128 << 10,
         "EXACT_BOUND_FILE")
    raw = path.read_bytes()
    need(len(raw) == info.st_size and (pin is None or sha(raw) == pin), "PINNED_BYTES_CHANGED")
    return raw


def write(path, value):
    raw = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return sha(raw)


def load(path, name, pin):
    raw = read(path, pin)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def process(pid):
    ptr = Path("/proc") / str(pid)
    try:
        values = (ptr / "stat").read_text().rsplit(") ", 1)[1].split()
        return dict(uid=ptr.stat().st_uid, startticks=int(values[19]), state=values[0],
                    cgroup=(ptr / "cgroup").read_text())
    except (FileNotFoundError, ProcessLookupError):
        return None


def compute(role, scope, observation, capture=None):
    need(os.geteuid() == 154459 and socket.gethostname().split(".")[0] == NODE
         and os.environ.get("SLURM_JOB_ID") == PARENT
         and not os.environ.get("SLURM_STEP_GPUS"), "EXACT_ZERO_GRES_OBSERVER")
    step = PARENT + "." + os.environ["SLURM_STEP_ID"]
    worker_path = RESULTS / ("training80-dcu-standby-" + ORIGINAL) / NODE / "worker.json"
    rec = json.loads(read(worker_path, WORKER))
    pid = rec["worker_pid"]
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    owned = process(pid)
    if role == "capture":
        need(owned is not None and owned["uid"] == os.getuid() and owned["state"] not in {"Z", "X"}
             and re.search(r"/job_1103606(?:\.scope)?/step_5291(?:\.scope)?(?:/|$|\n)", owned["cgroup"]),
             "WORKER_NOT_IN_ORIGINAL_EXACT_NUMBERED_SCOPE")
        return dict(request=scope, step=step, boot=boot, pid=pid, startticks=owned["startticks"],
                    holder=HOLDER, worker_SHA256=WORKER, expected_SHA256=EXPECTED)
    need(capture["holder"] == HOLDER and capture["request"] == scope and capture["boot"] == boot
         and capture["pid"] == pid and capture["worker_SHA256"] == WORKER
         and (owned is None or owned["startticks"] != capture["startticks"] or owned["state"] in {"Z", "X"}),
         "ORIGINAL_HELD_PROCESS_IS_STILL_PRESENT")
    snapshot = load(BASE / "snapshot.py", "gemma_original_holder_snapshot", SNAPSHOT)
    snapshot.NODE = NODE
    native = snapshot.snapshot(False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", PORT))
    need(native["step"] == step and native["boot_id"] == boot and native["node"] == NODE
         and native["kfd_holder_count"] == 0 and native["full_fd_inventory_performed"] is True
         and sorted(native["pci"]) == sorted(rec["pci"]), "INDEPENDENT_COMPLETE_PHYSICAL_POST")
    native.update(request_id=observation, phase="post", master_port=PORT, master_port_available=True,
                  owned_processes_remaining=[], owned_registry_present=True, held_reaped=True)
    return native


def account_observer(guard, args, role, work, scope, observation, capture_pin=None):
    label = "gemma-resume21-holder-" + role + "-" + scope[:12]
    argv = ["srun", "--threads=1", "--exact", "--immediate=5", "--jobid=" + PARENT,
            "--nodelist=" + NODE, "--nodes=1", "--ntasks=1", "--cpus-per-task=2", "--mem=2048M",
            "--gres=none", "--time=00:01:00", "--job-name=" + label, HOST, "-I", "-S", "-B", str(HERE / "handoff.py"),
            role, "--scope", scope, "--observation", observation]
    if capture_pin is not None:
        argv += ["--capture", str(work / "incumbent-owner.json"), "--capture-sha", capture_pin]
    [line] = guard.query(*argv)
    value = json.loads(line)
    deadline = time.monotonic() + 12
    while True:
        row = guard.exact_row(value["step"], allow_missing=True)
        if row and row[2:4] == ["COMPLETED", "0:0"]:
            break
        need(time.monotonic() < deadline and (row is None or row[2] in {"PENDING", "RUNNING", "COMPLETING"}),
             "MISSING_OBSERVER_NUMBERED_TERMINAL")
        time.sleep(.4)
    need(row[1] == label and row[5:7] == [NODE, "cpu=2,mem=2G,node=1"], "EXACT_OBSERVER_ROW")
    return value, row


def start(args):
    raw = read(args.claim, args.claim_sha)
    claim = json.loads(raw)
    need(claim["request"] == args.scope and claim["holder"] == HOLDER and claim["stage"] == STAGE_ID
         and claim["node"] == NODE and claim["clone_base_manifest"] == "a0ae36f5c810ee4294fda03be4c0cc340a52b413ceb2534d455c4441f81d37db"
         and args.keeper_sha == claim["keeper_manifest_SHA256"] and len(args.publication) == 40,
         "EXACT_PUBLISHED_ONE_ATTEMPT")
    k = load(HERE / "keeper.py", "gemma_checked_keeper", claim["keeper_SHA256"])
    scope_file = HERE / "scope.json"
    k.configure(scope_file, claim["scope_SHA256"])
    owner, base = k.load_sources(BASE, claim["keeper_manifest_SHA256"])
    need(k.static_proof(owner)["passed"] is True and k.PREFLIGHT_SHA == claim["preflight_SHA256"],
         "BEFORE_RELEASE_STATIC_MOUNTS_MUST_PASS")
    k.original_and_stage(owner, base.contract.Clock(time.time()), k.run_query)
    need(not (k.ROOT / "authority").exists() and not (k.ROOT / "resumed").exists(), "DIAGNOSTIC_ALREADY_RESERVED")
    guard = load(HERE / "legacy_handoff.py", "gemma_checked_release", RELEASE)
    guard.NODE, guard.HOLDER, guard.STANDBY_REQUEST = NODE, HOLDER, ORIGINAL
    guard.STANDBY = RESULTS / ("training80-dcu-standby-" + ORIGINAL)
    guard.STANDBY_LABEL = "training80-dcu-standby-" + ORIGINAL[:12] + "-" + NODE
    work = RESULTS / ("gemma-resume21-standby-handoff-" + args.scope)
    work.mkdir(mode=0o700)
    write(work / "intent.json", dict(request=args.scope, stage=STAGE_ID, holder=HOLDER,
                                    publication=args.publication, auto_replay=False))
    with os.fdopen(os.open(SHARED, os.O_RDWR | os.O_NOFOLLOW), "rb") as lock:
        need(stat.S_ISREG(os.fstat(lock.fileno()).st_mode), "ORIGINAL_SHARED_LOCK")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(guard.standby_receipts()[:2] == (EXPECTED, WORKER), "INCUMBENT_RECEIPTS_CHANGED")
        captured, capture_row = account_observer(guard, args, "capture", work, args.scope, args.observation)
        cap = write(work / "incumbent-owner.json", captured)
        write(work / "incumbent-observer-accounting.json", capture_row)
        holder, pci, _, _, signalled = guard.release_holder(work, STAGE_ID)
        after, row = account_observer(guard, args, "post", work, args.scope, args.observation, cap)
        need(sorted(after["pci"]) == sorted(pci) and guard.node_occupancy() == ({}, set()), "UNEXPECTED_NEW_PLACEMENT")
        release_path = work / "release.json"
        release_pin = write(release_path, dict(holder_row=holder, post_row=row, post_physical=after, holder_owner_SHA256=cap,
                                              authenticated_original_holder=True, independent_observer=True,
                                              observation_request=args.observation))
    now = time.time()
    grant = dict(request=STAGE_ID, parent=PARENT, node=NODE, label=LABEL,
                 keeper_manifest_SHA256=args.keeper_sha, scope_SHA256=claim["scope_SHA256"],
                 preflight_SHA256=claim["preflight_SHA256"], worker_manifest_SHA256=k.WORKER_SHA, stage_SHA256=k.STAGE_SHA,
                 correction_SHA256=k.CORRECTION_SHA, holder_release_SHA256=release_pin, dispatch_request=args.scope,
                 issued_epoch=now, valid_until=now+2500, root_GO=True, ordinary_excluded=True, single_gpu_attempt=True,
                 no_incumbent_signal=True)
    gp = work / "grant.json"
    pin = write(gp, grant)
    write(work / "dispatch-once.json", dict(request=args.scope, holder_signalled=signalled, holder_post=row[0],
                                           release_SHA256=release_pin, grant_SHA256=pin))
    os.execv(HOST, [HOST, "-I", "-S", "-B", str(HERE / "keeper.py"), "start", "--base", str(BASE),
                    "--manifest-sha", args.keeper_sha, "--scope-file", str(scope_file), "--scope-sha", claim["scope_SHA256"], "--grant", str(gp), "--grant-sha", pin,
                    "--release", str(release_path)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("start", "capture", "post"))
    for item in ("scope", "observation"):
        p.add_argument("--" + item, required=True)
    for item in ("claim", "capture"):
        p.add_argument("--" + item, type=Path)
    for item in ("claim-sha", "keeper-sha", "capture-sha", "publication"):
        p.add_argument("--" + item)
    args = p.parse_args()
    os.umask(0o077)
    os.environ.update(TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="standard")
    if args.mode == "start":
        start(args)
    else:
        capture = json.loads(read(args.capture, args.capture_sha)) if args.mode == "post" else None
        print(json.dumps(compute(args.mode, args.scope, args.observation, capture), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
