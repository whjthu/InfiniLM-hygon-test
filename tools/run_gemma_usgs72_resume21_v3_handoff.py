"""Perform one root-authorized transition from the exact published standby to Gemma."""

import fcntl
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time


R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
PARENT, NODE, UID = "1103606", "f13r1n12", 154459
HOST = "/usr/local/python3.12/bin/python3"
OLD = R / "incoming/gemma-resume21-keeper-v2-8e44410c8bd443aeb1a6062dd0607cb7"
LEGACY_PIN = "0cac314f5f38d159d37c4e51b46628afccf975c7c5c75c6e0b18dd62bc8fd02b"
HOLDER_TRES = "cpu=8,gres/dcu=8,mem=16G,node=1"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def read(path, pin=None, limit=128 << 10):
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file()
            and 0 < path.stat().st_size <= limit, "EXACT_ABSOLUTE_CUSTODY_INPUT")
    body = path.read_bytes()
    require(len(body) <= limit and (pin is None or digest(body) == pin), "CUSTODY_INPUT_SHA")
    return body


def store(path, value):
    body = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    return digest(body)


def legacy_guard(claim):
    source = OLD / "legacy_handoff.py"
    spec = importlib.util.spec_from_file_location("trusted_exact_standby_release", source)
    module = importlib.util.module_from_spec(spec)
    exec(compile(read(source, LEGACY_PIN), str(source), "exec"), module.__dict__)
    module.NODE, module.HOLDER, module.STANDBY_REQUEST = NODE, claim["holder"], claim["standby_request"]
    module.STANDBY = R / "results" / ("training80-dcu-standby-" + claim["standby_request"])
    module.STANDBY_LABEL = "training80-dcu-standby-" + claim["standby_request"][:12] + "-" + NODE
    return module


def observe(role, argv, guard, claim, capture=None):
    label = "gemma-resume21-holder-" + role + "-" + claim["request"][:12]
    command = ["srun", "--threads=1", "--exact", "--immediate=5", "--jobid=" + PARENT, "--nodelist=" + NODE,
               "--nodes=1", "--ntasks=1", "--cpus-per-task=2", "--mem=2048M", "--gres=none", "--time=00:01:00",
               "--job-name=" + label, *argv[:5], role, *argv[5:]]
    if capture:
        command += ["--capture", str(capture[0]), "--capture-sha", capture[1]]
    called = subprocess.run(command, capture_output=True, timeout=24)
    values = json.loads(called.stdout)
    require(called.returncode == 0 and not values.get("error_type") and values["step"].startswith(PARENT + "."),
            "ACTUAL_INDEPENDENT_HOLDER_OBSERVER_" + role.upper())
    stop = time.monotonic() + 12
    while True:
        row = guard.exact_row(values["step"], allow_missing=True)
        if row and row[2:4] == ["COMPLETED", "0:0"]:
            break
        require(time.monotonic() < stop and (row is None or row[2] in {"PENDING", "RUNNING", "COMPLETING"}),
                "ACTUAL_NUMBERED_HOLDER_OBSERVER_TERMINAL")
        time.sleep(0.35)
    require(row[1] == label and row[5:7] == [NODE, "cpu=2,mem=2G,node=1"], "EXACT_OBSERVER_ALLOCATION")
    return values, row


def dispatch(claim_path, claim_sha, adapter_manifest):
    claim = json.loads(read(claim_path, claim_sha, 16384))
    require(os.getuid() == UID and sys.platform == "linux"
            and claim["schema"] == "GEMMA_CP20_TO21_V3_ROOT_HANDOFF_PUBLISHED"
            and claim["parent"] == PARENT and claim["node"] == NODE
            and claim["root_GO"] is claim["ordinary_excluded"] is claim["single_gpu_attempt"] is True
            and claim["automatic_signal_allowed"] is claim["automatic_launch_allowed"] is False
            and claim["wrapper_only_once"] is True and claim["dcu"] == 8
            and re.fullmatch("[0-9a-f]{40}", claim["publication"])
            and claim["adapter_manifest_SHA256"] == adapter_manifest, "EXACT_ROOT_SIGNED_TRANSITION")
    require(all(re.fullmatch("[0-9a-f]{32}", claim[name]) for name in ("request", "stage", "standby_request"))
            and re.fullmatch(r"1103606\.\d+", claim["holder"]) and claim["holder"] != "1103606.5291"
            and time.time() < claim["valid_until"], "EXACT_CURRENT_STANDBY_AND_AUTHORITY")
    root = claim_path.parent
    adapter = root / "adapter.py"
    manifest_path = root / "SOURCE_FILES.json"
    inv = json.loads(read(manifest_path, adapter_manifest))
    require(set(inv) == {"adapter.py", "test_local.py", "HANDOFF.md"}, "ADAPTER_SOURCE_SET")
    for name, pin in inv.items():
        require(len(read(root / name, pin["SHA256"])) == pin["bytes"], "EXACT_ADAPTER_MEMBER")
    request = claim["stage"]
    keeper = R / "incoming" / ("gemma-resume21-keeper-v3-" + request)
    stage = R / "incoming" / ("training-gemma-usgs72-resume21-owner-stage-" + request)
    require(digest(read(keeper / "SOURCE_FILES.json")) == claim["keeper_manifest_SHA256"], "V3_KEEPER_INSTALLED")
    read(stage / "scope.json", claim["scope_SHA256"], 8192)
    results = R / "results"
    output = results / ("training-gemma-usgs72-resume21-light-" + request)
    require(not any(os.path.lexists(output / p) for p in ("holder-handoff-v3", "authority", "resumed")),
            "ALREADY_HAS_HANDOFF_OR_GPU_ATTEMPT")
    args = [HOST, "-I", "-S", "-B", str(adapter), "--claim", str(claim_path), "--claim-sha", claim_sha,
            "--scope-file", str(stage / "scope.json"), "--scope-sha", claim["scope_SHA256"],
            "--manifest-sha", adapter_manifest, "--publication", claim["publication"],
            "--keeper-dir", str(keeper), "--base", str(OLD / "base"), "--v2-handoff", str(OLD / "handoff.py"),
            "--legacy-handoff", str(OLD / "legacy_handoff.py")]
    guard = legacy_guard(claim)
    shared = results / ".training80-dcu-standby.lock"
    with os.fdopen(os.open(shared, os.O_RDWR | os.O_NOFOLLOW), "rb") as lock:
        require(stat.S_ISREG(os.fstat(lock.fileno()).st_mode), "EXACT_SHARED_CUSTODY_LOCK")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        running = guard.exact_row(claim["holder"])
        require(running[1:4] == [guard.STANDBY_LABEL, "RUNNING", "0:0"] and running[5:7] == [NODE, HOLDER_TRES],
                "EXACT_STILL_LIVE_PUBLISHED_HOLDER")
        require(guard.standby_receipts()[:2] == (claim["expected_SHA256"], claim["worker_SHA256"]),
                "ORIGINAL_STANDBY_FILES_CHANGED")
        store(root / "custody-intent.json", dict(holder=claim["holder"], request=claim["request"], replay=False))
        cap, caprow = observe("capture", args, guard, claim)
        capfile = root / "incumbent-owner.json"
        cappin = store(capfile, cap)
        store(root / "incumbent-capture-accounting.json", caprow)
        require(cap["holder"] == claim["holder"] and cap["submission_SHA256"] == claim["submission_SHA256"],
                "EXACT_LIVE_ORIGINAL_CAP_BEFORE_SIGNAL")
        holder, pci, _, _, signalled = guard.release_holder(root, claim["stage"])
        physical, postrow = observe("post", args, guard, claim, (capfile, cappin))
        require(signalled and sorted(physical["pci"]) == sorted(pci) and guard.node_occupancy() == ({}, set()),
                "EXACT_SAME_EIGHT_DEVICES_NOW_CLEAN")
        postfile = root / "incumbent-post.json"
        postpin = store(postfile, physical)
        accountfile = root / "incumbent-accounting.json"
        accountpin = store(accountfile, dict(holder_running=running, capture=caprow, holder_terminal=holder,
                          post=postrow, controller_after={}, queue_after=[], checked_epoch=time.time()))
        terminal = guard.STANDBY / NODE / "terminal.json"
        completed = subprocess.run([*args[:5], "bind", *args[5:], "--capture", str(capfile), "--capture-sha", cappin,
                    "--post", str(postfile), "--post-sha", postpin, "--accounting", str(accountfile),
                    "--accounting-sha", accountpin, "--holder-terminal-sha", digest(read(terminal))],
                    capture_output=True, timeout=18)
        result = json.loads(completed.stdout)
        store(root / "bind-return.json", dict(rc=completed.returncode, bounded_detail=result))
        require(completed.returncode == 0 and result["dispatch"] == claim["request"]
                and result["request"] == request and result["holder"] == claim["holder"]
                and result["independent_post"] == postrow[0]
                and result["automatic_keeper_execution"] is False, "EXACT_ADAPTER_RENDER_ACCEPTED")
        command = result["keeper_argv"]
        require(command[:6] == [HOST, "-I", "-S", "-B", str(keeper / "keeper.py"), "start"]
                and time.time() < result["grant_expires_without_keeper_start_epoch"], "EXACT_FRESH_KEEPER_ARGV")
        store(root / "dispatch-once.json", dict(dispatch=claim["request"], actual_holder=holder[0],
                independent_post=postrow[0], grant_SHA256=result["keeper_grant_SHA256"]))
    os.execv(HOST, command)


if __name__ == "__main__":
    require(len(sys.argv) == 4, "EXACT_CLAIM_AND_ADAPTER_IDENTITY_ARGUMENTS")
    os.umask(0o077)
    os.environ.update(TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="standard")
    dispatch(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
