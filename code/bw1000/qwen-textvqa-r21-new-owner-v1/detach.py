"""Give the renewed Qwen v5 owner one fresh physical admission and one detach."""

import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014/results")
HOST = "/usr/local/python3.12/bin/python3"
OLD = "63fcb8fcab2e4d77897ddcab6ee72f90"
FENCE_SHA = "1bc38bb951eee8a607831f6f817e94dde5b115096703d0a9cefa07500b842d12"
COLLECTOR_SHA = "31941c09083818edda4296bddd9407b209063c31347ce2d2c44a7437abe3cac2"
MODEL_BYTES = 17545907231


def need(condition, code):
    if not condition:
        raise ValueError(code)


def digest(value):
    return sha256(value).hexdigest()


def wire(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def read(path, limit, expected):
    need(path.resolve() == path and stat.S_ISREG(path.lstat().st_mode), "EXACT_CANONICAL_EVIDENCE")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    need(0 < len(raw) <= limit and digest(raw) == expected, "EXACT_EVIDENCE_SHA")
    return json.loads(raw)


def write(directory, name, value, *, raw=False):
    path = directory / name
    data = value if raw else wire(value)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return str(path), digest(data)


def require_stage(run, claim):
    cancelled = ROOT / ("qwen-textvqa-first-two-" + OLD) / "qwen-r20-v5-live/cancelled-original-request.json"
    read(cancelled, 8192, FENCE_SHA)
    need(not any(os.path.lexists(run / name) for name in (
        "intent.json", "keeper-intent.json", "qwen-r21-renewed-live", "never-populated-python-cache",
    )), "NEW_SCOPE_ALREADY_HAS_AN_OWNER")
    assets = read(run / "assets-rehashed.json", 524288, claim["asset_SHA256"])
    need(assets["model_files"] == 14 and assets["framework_files"] == 393
         and assets["model_bytes"] == MODEL_BYTES
         and assets["source_manifest_SHA256"] == claim["source_manifest_SHA256"], "EXACT_RENEWED_ASSET_RECEIPT")
    proof = claim["import_proof"]
    result = read(run / ("py310-import-" + proof["request"] + ".json"), 262144, proof["result_SHA256"])
    row = proof["terminal"]
    need(result["owner_request"] == claim["request"] and result["numeric_step"] == row[0]
         and row[2:4] == ["COMPLETED", "0:0"] and result["GPU"] == 0
         and result["state"] == "EXACT_PYTHON310_ZERO_GRES_IMPORT_PASS", "EXACT_RENEWED_IMPORT_RESULT")


def physical(claim, collector, environment):
    need(digest(collector) == COLLECTOR_SHA, "EXACT_QWEN_PHYSICAL_COLLECTOR")
    namespace = {"__name__": "qwen_existing_physical_collector"}
    exec(compile(collector, "<pinned admission source>", "exec"), namespace)
    nonce, port = claim["physical_probe_request"], claim["port"]
    start = time.monotonic()
    cmd = [*namespace["exact_collector"](nonce), "--port", str(port)]
    raw = subprocess.check_output(cmd, timeout=47, env=environment, stdin=subprocess.DEVNULL)
    need(0 < len(raw) < 200000 and time.monotonic() - start < 55, "BOUNDED_NEW_QWEN_PHYSICAL_RECEIPT")
    report = json.loads(raw)
    n = report["nodes"][claim["node"]]
    need(report["request_id"] == nonce and report["complete"]
         and report["device_probe_scope"] == "PRIORITY_ONLY"
         and report["requested_priority_nodes"] == [claim["node"]]
         and len(report["requested_held_nodes"]) == 79
         and n["parent"] == claim["parent"] and n["ports_checked"] == [port] and not n["active_steps"]
         and len(n["PCIs"]) == len(set(n["PCIs"])) == 8
         and all(n[key] is True for key in ("membership_valid", "device_probe_observed", "KFD_clean", "PID_clean", "ports_clean")),
         "EXACT_EIGHT_CLEAR_QWEN_DEVICES")
    identifier = n["device_probe_step"]
    need(re.fullmatch(r"1103606\.[0-9]+", identifier), "EXACT_NUMERIC_QWEN_PHYSICAL_STEP")
    args = ["sacct", "-nP", "-j", identifier, "-S", "2026-12-01",
            "-o", "JobIDRaw,JobName%120,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End"]
    for _ in range(3):
        text = subprocess.check_output(args, timeout=8, env=environment, text=True)
        rows = [line.split("|") for line in text.splitlines() if line.split("|")[0] == identifier]
        if len(rows) == 1 and rows[0][2:4] == ["COMPLETED", "0:0"]:
            row = rows[0]
            break
        time.sleep(1)
    else:
        raise ValueError("QWEN_PHYSICAL_PROBE_TERMINAL_UNOBSERVED")
    need(len(row) == 9 and row[5:7] == [claim["node"], "cpu=1,mem=256M,node=1"]
         and time.monotonic() - start < 55, "EXACT_FRESH_QWEN_PHYSICAL_TERMINAL")
    return raw, row


def send(claim, collector, transport):
    need(os.getuid() == 154459 and claim["GPU_GO"] is True and claim["old_request"] == OLD
         and (claim["parent"], claim["node"]) == ("1103606", "f13r1n09")
         and re.fullmatch(r"[0-9a-f]{32}", claim["request"]) and claim["request"] != OLD,
         "EXACT_QWEN_RENEWED_SCOPE")
    run = ROOT / ("qwen-textvqa-first-two-" + claim["request"])
    os.umask(0o077)
    env = dict(os.environ, TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="standard")
    lock = ROOT / ".training80-dcu-standby.lock"
    with os.fdopen(os.open(lock, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
        a, b = os.fstat(stream.fileno()), lock.lstat()
        need(stat.S_ISREG(a.st_mode) and a.st_uid == os.getuid()
             and (a.st_ino, a.st_dev) == (b.st_ino, b.st_dev), "EXACT_SHARED_ADMISSION_LOCK")
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require_stage(run, claim)
        snapshot, row = physical(claim, collector, env)
        scope = {key: claim[key] for key in ("request", "parent", "node", "publication", "port", "source_manifest_SHA256")}
        root = run / "qwen-r21-renewed-live"
        root.mkdir(mode=0o700)
        _, physical_sha = write(root, "physical.json", snapshot, raw=True)
        import_path, import_sha = write(root, "import-proof.json", claim["import_proof"])
        coordinator, receipt_sha = write(root, "coordinator.json", dict(
            request=claim["request"], transport=transport, terminal=row, physical_SHA256=physical_sha,
            old_request=OLD, old_fence_SHA256=FENCE_SHA, import_SHA256=import_sha,
        ))
        t = time.time()
        auth = {k: scope[k] for k in ("request", "parent", "node", "publication")}
        auth.update(coordinator_evidence_SHA256=receipt_sha, exclusive_no_other_dispatch=True,
                    ordinary_reservation_reconciled=True, legacy_bridge_state="VERIFIED_NO_LEGACY_OWNER",
                    observed_epoch=t, expires_epoch=t + 1830)
        scope.update(DCU=8, CPU=64, memory_MiB=224000, whole_s=1720, GPU_GO=True, exclusive_node=True,
                     replay_allowed=False, import_proof_SHA256=import_sha)
        sp, sp_sha = write(root, "scope.json", scope)
        ap, ap_sha = write(root, "authority.json", auth)
        command = [HOST, "-E", "-s", "-B", "-X", "pycache_prefix=" + str(run / "never-populated-python-cache"),
                   str(run / "src/owner.py"), "detach", "--run", str(run),
                   "--source-sha", claim["source_manifest_SHA256"], "--scope", sp, "--scope-sha", sp_sha,
                   "--authority", ap, "--authority-sha", ap_sha,
                   "--coordinator-proof", coordinator, "--assets-sha", claim["asset_SHA256"], "--import-proof", import_path]
        proc = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, env=env, timeout=47)
        result = dict(scope=scope["request"], physical_step=row, detach_rc=proc.returncode,
                      detached=json.loads(proc.stdout) if proc.returncode == 0 else None,
                      keeper_intent=(run / "keeper-intent.json").is_file(), no_replay=True)
        if proc.returncode:
            result["stderr_tail"] = proc.stderr.decode(errors="replace").splitlines()[-6:]
        write(root, "detach-return.json", result)
        return result
