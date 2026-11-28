"""Read captured holder custody and render a V3 keeper grant. Never submit or signal."""
import argparse
import ast
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import sys
import time

HERE = Path(__file__).resolve().parent
R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
RESULTS = R / "results"
HOST = "/usr/local/python3.12/bin/python3"
PARENT, NODE, UID = "1103606", "f13r1n12", 154459
KEEPER_SHA = "40a2c81d7eaee4b0598c1fd228a70cf715e05f2ba7befad33eae4bfa68dee020"
KEEPER_MANIFEST = "18750d55626a8ead309df406439467c0a28c89b5b1fa2f212761abf4db2424b2"
V2 = "3479c0caf6a5d0b0dd8411c5d4102b74efe2963a3ffbfb3b48906b2d6d976b96"
LEGACY = "0cac314f5f38d159d37c4e51b46628afccf975c7c5c75c6e0b18dd62bc8fd02b"
SNAPSHOT = "98b45c22130c1e39a14ebb7393d85f2a763ffc2417de35a4f57fa303f3f05b8a"
HEX = re.compile("[0-9a-f]{64}")
UUID = re.compile("[0-9a-f]{32}")
STEP = re.compile(PARENT + r"\.(\d+)")
TRES = "cpu=8,gres/dcu=8,mem=16G,node=1"


def need(test, code):
    if not test:
        raise ValueError(code)


def digest(raw):
    return sha256(raw).hexdigest()


def read(path, expected=None, cap=128 << 10):
    before = path.lstat()
    need(path.is_absolute() and path.resolve(strict=True) == path and stat.S_ISREG(before.st_mode)
         and 0 < before.st_size <= cap, "BOUNDED_CANONICAL_INPUT")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as stream:
        first = os.fstat(stream.fileno())
        raw = stream.read(cap + 1)
        final = os.fstat(stream.fileno())
    key = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
    need(key(before) == key(first) == key(final) == key(path.lstat()) and len(raw) == before.st_size
         and (expected is None or HEX.fullmatch(expected) and digest(raw) == expected), "STABLE_EXACT_EVIDENCE_SHA")
    return raw


def write(path, value):
    raw = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return digest(raw)


def inspect_claim(args, keeper, now):
    info = args.claim.lstat()
    need(info.st_uid == UID and stat.S_IMODE(info.st_mode) == 0o600, "PRIVATE_PUBLISHED_ROOT_AUTHORITY_FILE")
    claim = json.loads(read(args.claim, args.claim_sha, 16384))
    need(claim["schema"] == "GEMMA_CP20_TO21_V3_ROOT_HANDOFF_PUBLISHED"
         and re.fullmatch("[0-9a-f]{40}", args.publication) and claim["publication"] == args.publication
         and claim["adapter_manifest_SHA256"] == args.manifest_sha and claim["keeper_manifest_SHA256"] == KEEPER_MANIFEST
         and claim["stage"] == keeper.REQUEST and claim["port"] == keeper.PORT and claim["scope_SHA256"] == args.scope_sha
         and claim["stage_SHA256"] == keeper.STAGE_SHA and claim["preflight_SHA256"] == keeper.PREFLIGHT_SHA
         and claim["cold_cache_5358_SHA256"] == keeper.CACHE_RESULT_SHA
         and claim["parent"] == PARENT and claim["node"] == NODE
         and claim["root_GO"] is claim["ordinary_excluded"] is claim["single_gpu_attempt"] is True
         and claim["automatic_signal_allowed"] is False and claim["automatic_launch_allowed"] is False
         and len({keeper.REQUEST, claim["request"], claim["observation"], claim["standby_request"]}) == 4
         and all(UUID.fullmatch(claim[name]) for name in ("request", "observation", "standby_request"))
         and all(HEX.fullmatch(claim[name]) for name in ("expected_SHA256", "worker_SHA256", "submission_SHA256"))
         and STEP.fullmatch(claim["holder"]) and int(STEP.fullmatch(claim["holder"])[1]) >= 5353
         and (claim["holder"] != keeper.LAST_OBSERVED_HOLDER
              or claim["standby_request"] == "ee25521c7f1ab7fa2fa909751b57e79c")
         and type(claim["issued_epoch"]) in (int, float) and math.isfinite(claim["issued_epoch"])
         and 0 <= now - claim["issued_epoch"] <= 300
         and type(claim["valid_until"]) in (int, float) and now < claim["valid_until"] <= claim["issued_epoch"] + 300,
         "EXACT_CURRENT_ROOT_PUBLISHED_ONE_HANDOFF")
    return claim


def exact_ast(path, pin, selected):
    tree = ast.parse(read(path, pin))
    matches = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in selected]
    need(len(matches) == len(selected) and {node.name for node in matches} == set(selected),
         "EXACT_HISTORIC_READONLY_HELPER_SET")
    return ast.Module(body=matches, type_ignores=[])


def original_compute(v2, legacy, base, claim):
    # No execution of the original controller, scheduler, subprocess, signal, or exec roles.
    common = {"__name__": "gemma_v2_original_compute_only", "stat": stat, "re": re, "Path": Path,
              "os": os, "json": json, "socket": socket, "importlib": importlib, "hashlib": __import__("hashlib"),
              "sha256": sha256, "digest": digest, "need": need, "require": need}
    frozen = dict(common, read=read, RESULTS=RESULTS, BASE=base, NODE=NODE, PARENT=PARENT, SNAPSHOT=SNAPSHOT,
                  HOLDER=claim["holder"], ORIGINAL=claim["standby_request"], PORT=claim["port"],
                  WORKER=claim["worker_SHA256"], EXPECTED=claim["expected_SHA256"])
    tree = exact_ast(v2, V2, ("load", "process", "compute"))
    old = r"/job_1103606(?:\.scope)?/step_5291(?:\.scope)?(?:/|$|\n)"
    replacement = rf"/job_{PARENT}(?:\.scope)?/step_{STEP.fullmatch(claim['holder'])[1]}(?:\.scope)?(?:/|$|\n)"
    matches = [node for node in ast.walk(tree) if isinstance(node, ast.Constant) and node.value == old]
    need(len(matches) == 1, "EXACT_ORIGINAL_NUMBERED_HOLDER_CGROUP_ANCHOR")
    matches[0].value = replacement
    exec(compile(tree, str(v2), "exec"), frozen)
    legacy_scope = dict(common, read=read, NODE=NODE, PARENT=PARENT, HOLDER=claim["holder"],
                        STANDBY_REQUEST=claim["standby_request"],
                        STANDBY=RESULTS / ("training80-dcu-standby-" + claim["standby_request"]),
                        STANDBY_LABEL=holder_label(claim))
    readonly = exact_ast(legacy, LEGACY, ("standby_receipts",))
    exec(compile(readonly, str(legacy), "exec"), legacy_scope)
    return frozen, legacy_scope["standby_receipts"]


def holder_label(claim):
    return "training80-dcu-standby-" + claim["standby_request"][:12] + "-" + NODE


def holder_paths(claim):
    owner = RESULTS / ("training80-dcu-standby-" + claim["standby_request"])
    return owner / NODE, owner / "submission-receipt.json"


def observer(role, args, claim):
    choose, evidence = original_compute(args.v2_handoff, args.legacy_handoff, args.base, claim)
    expected, worker_sha, worker = evidence()
    need((expected, worker_sha) == (claim["expected_SHA256"], claim["worker_SHA256"]),
         "ACTUAL_OWNED_V2_STANDBY_PLAN_AND_WORKER_PINS")
    folder, parent_receipt = holder_paths(claim)
    read(parent_receipt, claim["submission_SHA256"])
    if role == "capture":
        value = choose["compute"](role, claim["request"], claim["observation"])
        now = time.time()
        pins = []
        for index, pci in enumerate(worker["pci"]):
            raw = read(folder / f"card-{index}.json", cap=32768)
            pulse = json.loads(raw)
            need(pulse["pci"] == pci and pulse["synthetic"] is pulse["active"] is True
                 and pulse["dtype"] == "BF16" and pulse["calls"] > 0 and -1 <= now - pulse["epoch"] <= 25,
                 "ACTUAL_EIGHT_RECENT_BF16_COMPUTATION_PULSES")
            pins.append(digest(raw))
        return dict(**value, pci=sorted(worker["pci"]), observed_epoch=now, pulse_SHA256=pins,
                    submission_SHA256=claim["submission_SHA256"], actual_numbered_worker=True)
    raw = read(args.capture, args.capture_sha)
    capture = json.loads(raw)
    need(capture["expected_SHA256"] == expected and capture["submission_SHA256"] == claim["submission_SHA256"],
         "INDEPENDENT_POST_BINDS_EXACT_ORIGINAL_CAPTURE")
    return choose["compute"](role, claim["request"], claim["observation"], capture)


def actual_capture(capture, claim, keeper, now):
    need(capture["request"] == claim["request"] and capture["holder"] == claim["holder"]
         and capture["worker_SHA256"] == claim["worker_SHA256"] and capture["expected_SHA256"] == claim["expected_SHA256"]
         and capture["submission_SHA256"] == claim["submission_SHA256"] and capture["actual_numbered_worker"] is True
         and STEP.fullmatch(capture["step"]) and capture["step"] != claim["holder"]
         and type(capture["pid"]) is int and capture["pid"] > 0 and type(capture["startticks"]) is int
         and capture["startticks"] > 0 and re.fullmatch(r"[0-9a-f-]{36}", capture["boot"])
         and len(capture["pci"]) == len(set(capture["pci"])) == 8 and capture["pci"] == sorted(capture["pci"])
         and len(capture["pulse_SHA256"]) == len(set(capture["pulse_SHA256"])) == 8
         and all(HEX.fullmatch(item) for item in capture["pulse_SHA256"])
         and 0 <= now - capture["observed_epoch"] <= 300
         and keeper.utc(keeper.STAGE_ROW[8]) <= capture["observed_epoch"],
         "ACTUAL_ORIGINAL_CAPTURE_CURRENT_SCOPE_PID_BOOT_AND_EIGHT_PULSES")


def qualify_rows(accounting, claim, capture, physical, keeper, terminal, now):
    need(set(accounting) == {"holder_running", "capture", "holder_terminal", "post",
                              "controller_after", "queue_after", "checked_epoch"}
         and accounting["controller_after"] == {} and accounting["queue_after"] == []
         and 0 <= now - accounting["checked_epoch"] <= 30,
         "EXACT_FRESH_BOTH_SCHEDULER_VIEWS_CLEAR_AFTER_ORIGINAL_TERMINAL")
    rows = [accounting[key] for key in ("holder_running", "capture", "holder_terminal", "post")]
    need(all(type(row) is list and len(row) == 9 and all(type(v) is str for v in row) and STEP.fullmatch(row[0]) for row in rows),
         "EXACT_BOUND_NINE_COLUMN_ACCOUNTING_SHAPE")
    running, cap, holder, post = rows
    expected_tres = "cpu=2,mem=2G,node=1"
    for row, phase, step in ((cap, "capture", capture["step"]), (post, "post", physical["step"])):
        need(row[:4] == [step, "gemma-resume21-holder-" + phase + "-" + claim["request"][:12], "COMPLETED", "0:0"]
             and row[5:7] == [NODE, expected_tres] and keeper.row_closed(row, terminal, now) <= accounting["checked_epoch"] + 1,
             "EXACT_BOUND_ZERO_GRES_CAPTURE_AND_POST_ROWS")
    need(len({cap[0], holder[0], post[0]}) == 3 and running[0] == holder[0] == claim["holder"]
         and running[1] == holder[1] == holder_label(claim) and running[2:4] == ["RUNNING", "0:0"]
         and running[5:7] == holder[5:7] == [NODE, TRES] and holder[2:4] == ["COMPLETED", "0:0"]
         and keeper.utc(cap[7]) <= capture["observed_epoch"] <= keeper.utc(cap[8]) + 1
         and keeper.utc(cap[8]) <= keeper.utc(holder[8]) + 1 <= keeper.utc(post[7]) + 1
         and physical["boot_id"] == capture["boot"] and physical["pci"] == capture["pci"],
         "ORIGINAL_RUNNING_CAPTURE_TERMINAL_POST_AND_SAME_BOOT_EIGHT_PCI")
    return running, holder, post


def bind(args, keeper, owner, base, claim):
    now = time.time()
    snapshot = keeper.static_proof(owner)
    need(snapshot["installed_epoch"] <= now and snapshot["passed"] is True, "ACTUAL_NEW_STATIC_MOUNT_PREFLIGHT")
    raw_cache, stamp = owner.nofollow(keeper.CACHE_RESULT, keeper.CACHE_RESULT_BYTES, keeper.CACHE_RESULT_SHA)
    need(stamp["bytes"] == keeper.CACHE_RESULT_BYTES, "EXACT_ACTUAL_5358_RESULT_EXTENT")
    keeper.validate_cache_proof(json.loads(raw_cache))
    capture = json.loads(read(args.capture, args.capture_sha, 64 << 10))
    actual_capture(capture, claim, keeper, now)
    need(snapshot["installed_epoch"] <= capture["observed_epoch"], "STATIC_BEFORE_EXACT_LIVE_HOLDER_CAPTURE")
    physical = json.loads(read(args.post, args.post_sha, 64 << 10))
    accounting = json.loads(read(args.accounting, args.accounting_sha, 32 << 10))
    term = base.slurm_accounting.is_terminal
    running, holder, post = qualify_rows(accounting, claim, capture, physical, keeper, term, now)
    folder, parent = holder_paths(claim)
    read(parent, claim["submission_SHA256"])
    read(folder / "expected.json", claim["expected_SHA256"])
    read(folder / "worker.json", claim["worker_SHA256"])
    terminal = json.loads(read(folder / "terminal.json", args.holder_terminal_sha, 64 << 10))
    need((terminal["node"], terminal["step"], terminal["state"]) == (NODE, holder[0], "WORKER_RETURNED"),
         "ACTUAL_ORIGINAL_WORKER_RETURNED_RECEIPT")
    release = dict(holder_row=holder, post_row=post, post_physical=physical, holder_owner_SHA256=args.capture_sha,
                   authenticated_original_holder=True, independent_observer=True, observation_request=claim["observation"],
                   holder_observed_running_row=running, holder_observed_epoch=capture["observed_epoch"],
                   holder_worker_SHA256=claim["worker_SHA256"], holder_live_witness_SHA256=args.accounting_sha,
                   holder_expected_SHA256=claim["expected_SHA256"], holder_submission_SHA256=claim["submission_SHA256"],
                   holder_terminal_SHA256=args.holder_terminal_sha, independent_post_SHA256=args.post_sha)
    grant = dict(request=keeper.REQUEST, parent=PARENT, node=NODE, label=keeper.LABEL, port=keeper.PORT,
                 keeper_manifest_SHA256=KEEPER_MANIFEST, scope_SHA256=args.scope_sha,
                 preflight_SHA256=keeper.PREFLIGHT_SHA, worker_manifest_SHA256=keeper.WORKER_SHA,
                 stage_SHA256=keeper.STAGE_SHA, correction_SHA256=keeper.CORRECTION_SHA,
                 cold_cache_5358_SHA256=keeper.CACHE_RESULT_SHA, dispatch_request=claim["request"],
                 bound_holder_step=holder[0], holder_owner_SHA256=args.capture_sha,
                 holder_worker_SHA256=claim["worker_SHA256"], holder_live_witness_SHA256=args.accounting_sha,
                 issued_epoch=now, valid_until=now+2500, root_GO=True, ordinary_excluded=True,
                 single_gpu_attempt=True, no_incumbent_signal=True)
    keeper.verify_release(release, owner, keeper.PORT, term, now)
    keeper.verify_holder_witness(release, grant, now)
    need(not os.path.lexists(keeper.ROOT / "authority") and not os.path.lexists(keeper.ROOT / "resumed"),
         "V3_GUEST_ALREADY_HAS_AN_ATTEMPT")
    path = keeper.ROOT / "holder-handoff-v3"
    path.mkdir(mode=0o700)
    release_path, grant_path = path / "release.json", path / "grant.json"
    grant["holder_release_SHA256"] = write(release_path, release)
    grant_pin = write(grant_path, grant)
    keeper.private_grant(grant_path, grant_pin, owner, KEEPER_MANIFEST, time.time())
    argv = [HOST, "-I", "-S", "-B", str(args.keeper_dir / "keeper.py"), "start", "--base", str(args.base),
            "--manifest-sha", KEEPER_MANIFEST, "--scope-file", str(args.scope_file), "--scope-sha", args.scope_sha,
            "--grant", str(grant_path), "--grant-sha", grant_pin, "--release", str(release_path)]
    result = dict(request=keeper.REQUEST, dispatch=claim["request"], holder=holder[0], independent_post=post[0],
                  keeper_grant_SHA256=grant_pin, release_SHA256=grant["holder_release_SHA256"],
                  grant_expires_without_keeper_start_epoch=now+65, automatic_keeper_execution=False, signals_sent=0,
                  scheduler_calls=0, keeper_argv=argv)
    write(path / "rendered-only.json", result)
    return result


def foundation(args):
    inventory = json.loads(read(HERE / "SOURCE_FILES.json", args.manifest_sha, 16 << 10))
    need(set(inventory) == {"adapter.py", "test_local.py", "HANDOFF.md"}, "EXACT_ADAPTER_SOURCE_CLOSURE")
    for name, pin in inventory.items():
        need(len(read(HERE / name, pin["SHA256"])) == pin["bytes"], "EXACT_ADAPTER_MEMBER")
    path = args.keeper_dir / "keeper.py"
    raw = read(path, KEEPER_SHA)
    spec = importlib.util.spec_from_file_location("gemma_v3_keeper_exact", path)
    keeper = importlib.util.module_from_spec(spec)
    exec(compile(raw, str(path), "exec"), keeper.__dict__)
    keeper.configure(args.scope_file, args.scope_sha)
    owner, base = keeper.load_sources(args.base, KEEPER_MANIFEST)
    _, stage, docs = owner.load_stage(keeper.REQUEST, keeper.STAGE_SHA)
    proof = keeper.static_proof(owner)
    need(stage["stage_step"] == keeper.STAGE_ROW[0] and stage["port"] == keeper.PORT
         and stage["source_manifest_SHA256"] == keeper.WORKER_SHA and stage["original_CP20_correction_SHA256"] == keeper.CORRECTION_SHA
         and docs["assets.json"]["view"]["SHA256"] == keeper.VIEW_SHA and proof["passed"] is True,
         "FRESH_V3_ACTUAL_STAGE_PORT_SOURCE_STATIC")
    return keeper, owner, base


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("capture", "post", "bind"))
    for name in ("claim", "scope-file", "keeper-dir", "base", "v2-handoff", "legacy-handoff"):
        p.add_argument("--" + name, required=True, type=Path)
    for name in ("claim-sha", "scope-sha", "manifest-sha", "publication"):
        p.add_argument("--" + name, required=True)
    for name in ("capture", "post", "accounting"):
        p.add_argument("--" + name, type=Path)
        p.add_argument("--" + name + "-sha")
    p.add_argument("--holder-terminal-sha")
    args = p.parse_args()
    os.umask(0o077)
    try:
        need(sys.platform == "linux" and os.geteuid() == UID, "ACTUAL_PRIVATE_TARGET_PROJECT_USER")
        if args.mode in ("post", "bind"):
            need(args.capture is not None and HEX.fullmatch(args.capture_sha or ""), "EXACT_ORIGINAL_CAPTURE_REQUIRED")
        if args.mode == "bind":
            need(args.post is not None and args.accounting is not None and all(HEX.fullmatch(pin or "") for pin in
                 (args.post_sha, args.accounting_sha, args.holder_terminal_sha)), "EXACT_INDEPENDENT_COMPLETE_POST_AND_ACCOUNTING_REQUIRED")
        keeper, owner, base = foundation(args)
        claim = inspect_claim(args, keeper, time.time())
        value = bind(args, keeper, owner, base, claim) if args.mode == "bind" else observer(args.mode, args, claim)
        print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)
        return 0
    except Exception as exc:
        tag = str(exc) if re.fullmatch(r"[A-Z0-9_]+", str(exc)) else None
        print(json.dumps(dict(passed=False, phase=args.mode, error_type=type(exc).__name__, code=tag,
                              error_SHA256=digest(str(exc).encode()), signals_sent=0, scheduler_calls=0), sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
