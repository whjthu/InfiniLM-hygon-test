"""Authorize one published VGGT owner after exact n01 standby release."""
import argparse
from contextlib import contextmanager, redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import runpy
import socket
import stat
import subprocess
import sys
import time


R = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
HOST = "/usr/local/python3.12/bin/python3"
PARENT, NODE, UID = "1103606", "f13r1n01", 154459
REQUEST = "4883bbfb172f47688fd9f7bdf1f15897"
STANDBY = "315e386e175a443f878d077a70f9b0bb"
STEP = "1103606.6342"
OWNER_ROOT = R / "results/vggt-cp10-step11-n01-4883bbfb172f"
AUDIT = R / "results" / ("vggt-cp10-step11-n01-handoff-" + REQUEST)
STAGE_SHA = "d16e58ae17cfbc19ba0aac62d0efe11af0cf2f3fd851a3bf298fc34a80240d49"
MANIFEST = "f8377267a261d6fe5a5071aac4324f96a6e392395632a3e9e7e8bbf3281f09bc"
GUARD_SHA = "af9ecf3353272334289024dc615a63802181531fcb70086f92a78f4ba6d7907c"
STAGE_ROW = ["1103606.6372", OWNER_ROOT.name + "-stage", "COMPLETED", "0:0", "7", NODE,
             "cpu=2,mem=4G,node=1", "2026-11-30T22:30:21", "2026-11-30T22:30:28"]
HOLDER_LABEL = "training80-dcu-standby-" + STANDBY[:12] + "-" + NODE
HOLDER_TRES = {"cpu=8", "mem=16G", "gres/dcu=8", "node=1"}
HOLDER_PINS = {
    "expected.json": "2a20f791ebcd343152f4e72673f7030cfa18c9ea3be76ce64831b4cd6dd1300a",
    "submit.json": "d7f9cde97ffca9cea856300a28fa9b329605cb544402df0ccb6483987c2a224a",
    "worker.json": "e40a19913eb3dc6b3eaa9a5c68698321093738d775e18e7d8324d71d0dc0823a",
}
PORT = 44301
BOOT = re.compile(r"[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned(path, pin, limit=128 << 10):
    require(path == path.resolve(strict=True) and not path.is_symlink(), "EXACT_CANONICAL_INPUT")
    named = path.lstat()
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)), "rb") as stream:
        before = os.fstat(stream.fileno())
        raw = stream.read(limit + 1)
        after = os.fstat(stream.fileno())

    def fingerprint(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    # Windows fstat and lstat expose different ctime semantics. Recheck both
    # views against themselves, with strict same-inode identity across views.
    key = fingerprint(before)
    require(stat.S_ISREG(before.st_mode) and stat.S_ISREG(named.st_mode)
            and key == fingerprint(after) and fingerprint(named) == fingerprint(path.lstat())
            and key[:4] == fingerprint(named)[:4]
            and 0 < len(raw) == before.st_size <= limit and sha256(raw).hexdigest() == pin,
            "EXACT_STABLE_PINNED_INPUT")
    return raw


def validate_claim(claim, publication):
    require(re.fullmatch("[0-9a-f]{40}", publication) and
            (claim["request"], claim["parent"], claim["node"], claim["standby_request"],
             claim["standby_step"], claim["stage_SHA256"], claim["runtime_manifest_SHA256"],
             claim["stage_row"]) == (REQUEST, PARENT, NODE, STANDBY, STEP, STAGE_SHA, MANIFEST, STAGE_ROW)
            and claim["ordinary_excluded_until_post"] is claim["owner_GO"] is True
            and type(claim["port"]) is int and claim["port"] == PORT
            and claim["release_mode"] in {"NATURAL_ONLY", "OWNED_TERM_ALLOWED"}
            and claim["holder_SHA256"] == HOLDER_PINS, "EXACT_PUBLISHED_N01_CLAIM")
    return claim


def guard_namespace(path):
    raw = pinned(path, GUARD_SHA)
    source = raw.decode().split("def confirm_existing_release(", 1)[0]
    anchor = 'PARENT, NODE = "1194900", "f13r3n03"'
    require(source.count(anchor) == 1, "EXACT_SHARED_SD_XL_GUARD_ANCHOR")
    source = source.replace(anchor, f"PARENT, NODE = {PARENT!r}, {NODE!r}", 1)
    namespace = {"__name__": "vggt_standby_guard"}
    exec(compile(source, "vggt_standby_guard", "exec"), namespace)
    namespace["accounting"] = lambda handle: [row for line in namespace["query"](
        "sacct", "-n", "-P", "-j", handle, "-S", "2026-11-30T00:00:00",
        "--format=" + namespace["FIELDS"]) if len(row := line.split("|")) == 9 and row[0] == handle]
    return namespace


@contextmanager
def shared_lock():
    import fcntl
    path = R / "results/.training80-dcu-standby.lock"
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), "rb") as stream:
        fd, named = os.fstat(stream.fileno()), path.lstat()
        require(stat.S_ISREG(fd.st_mode) and fd.st_uid == UID and
                (fd.st_dev, fd.st_ino) == (named.st_dev, named.st_ino), "EXACT_PROJECT_STANDBY_LOCK")
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def load_owner():
    manifest = json.loads(pinned(OWNER_ROOT / "SOURCE_FILES.json", MANIFEST))
    pinned(OWNER_ROOT / "host.py", manifest["host.py"]["SHA256"])
    owner = runpy.run_path(str(OWNER_ROOT / "host.py"))
    owner["source"](OWNER_ROOT, MANIFEST)
    return owner


def check_stage(owner, guard):
    require(guard["accounting"](STAGE_ROW[0]) == [STAGE_ROW], "EXACT_INDEPENDENT_ORIGINAL_6372_TERMINAL")
    staged = owner["doc"](OWNER_ROOT / "stage.json", STAGE_SHA)
    ancestry = staged["ancestor_assets"]
    require((staged["request"], staged["parent"], staged["node"], staged["source_manifest_SHA256"]) ==
            (REQUEST, PARENT, NODE, MANIFEST) and staged["training_GO"] is False and staged["planned_updates"] == 2
            and (ancestry["request"], ancestry["framework_pinned_sources"], ancestry["upstream_pinned_files"]) ==
            (REQUEST, 396, 69) and ancestry["passed"] is True, "EXACT_DISABLED_ORIGINAL_STAGE")
    require(all(not os.path.lexists(OWNER_ROOT / name)
                for name in ("intent.json", "outcome.json", "gpu-row.json")), "EXACT_UNCONSUMED_OWNER_FILES")
    require(all(owner["selection"](owner["rows"](owner["q"]), 1, owner["label"](REQUEST, role)) is None
                for role in ("pre", "gpu", "post")), "EXACT_UNCONSUMED_OWNER_LABELS")


def exact_holder(row, status):
    return (len(row) == 9 and row[:4] == [STEP, HOLDER_LABEL, status, "0:0"] and row[5] == NODE
            and len(row[6].split(",")) == 4 and set(row[6].split(",")) == HOLDER_TRES)


def join_holder(claim, guard):
    label, folder, worker, pci = guard["verify_holder"](claim)
    require(label == HOLDER_LABEL and len(pci) == 8, "EXACT_6342_EIGHT_CARDS")
    for name, pin in HOLDER_PINS.items():
        pinned(folder / name, pin)
    [row] = guard["accounting"](STEP)
    control, queue = guard["current"]()
    if exact_holder(row, "RUNNING"):
        require(claim["release_mode"] == "OWNED_TERM_ALLOWED"
                and guard["exclusive_interruptible_holder"](control, queue, STEP, HOLDER_LABEL),
                "EXACT_EXCLUSIVE_PUBLISHED_TERM_PERMISSION")
    else:
        require(exact_holder(row, "COMPLETED") and not control and not queue, "EXACT_TERMINAL_EMPTY_N01")
    return label, folder, worker, pci, row[2]


def probe_main(port):
    require(port == PORT and os.getuid() == UID and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
            and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "(null)", "0"), "EXACT_ZERO_GRES_PROBE")
    owner = load_owner()
    original = owner["ancestor"](OWNER_ROOT, REQUEST)
    stdout = io.StringIO()
    with redirect_stdout(stdout):
        original.host_snapshot(OWNER_ROOT)
    value = json.loads(stdout.getvalue())
    with socket.socket() as port_check:
        port_check.bind(("127.0.0.1", port))
    return dict(value, request=REQUEST, port=port, port_clear=True)


def physical_probe(producer, port, pci, guard):
    label = "vggt-cp10-step11-release-" + REQUEST[:12]
    command = ["srun", "--jobid=" + PARENT, "--exact", "--immediate=5", "--threads=1", "--chdir=/",
               "--nodes=1", "--ntasks=1", "--nodelist=" + NODE, "--cpus-per-task=2", "--mem=4096M",
               "--gres=none", "--time=00:01:00", "--job-name=" + label,
               HOST, "-I", "-S", "-B", str(producer), "probe", "--port", str(port)]
    proc = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=55, check=False)
    guard["save"](AUDIT / "probe-transport.json", dict(returncode=proc.returncode,
        stdout_SHA256=sha256(proc.stdout).hexdigest(), stderr_SHA256=sha256(proc.stderr).hexdigest()))
    require(proc.returncode == 0 and len(proc.stdout) <= 16 << 10, "EXACT_FRESH_ZERO_GRES_PROBE_RC")
    value = json.loads(proc.stdout)
    require(re.fullmatch(r"1103606\.[0-9]+", value["step"]) and value["request"] == REQUEST
            and value["node"] == NODE and value["pci"] == pci and BOOT.fullmatch(value["boot_id"])
            and value["mode"] == "host_complete" and value["actual_host_numeric_cgroup"] is True
            and value["full_fd_inventory_performed"] is True and value["kfd_holder_count"] == 0
            and value["port"] == port and value["port_clear"] is True, "EXACT_N01_PCI_KFD_FD_BOOT_PORT")
    for delay in (0, .3, .6, 1, 2, 4):
        time.sleep(delay)
        rows = guard["accounting"](value["step"])
        if len(rows) == 1 and rows[0][1:4] == [label, "COMPLETED", "0:0"]:
            row = rows[0]
            require(row[5] == NODE and set(row[6].split(",")) in (
                {"cpu=2", "mem=4G", "node=1"}, {"cpu=2", "mem=4096M", "node=1"}),
                "EXACT_2CPU_4G_ZERO_GRES_TERMINAL")
            return dict(value, accounting=row)
    raise ValueError("ORIGINAL_N01_PROBE_TERMINAL_UNKNOWN")


def owner_argv(release_path, release_sha, authority_path, authority_sha):
    return [HOST, "-I", "-S", "-B", str(OWNER_ROOT / "host.py"), "start", "--request", REQUEST,
            "--manifest-sha", MANIFEST, "--stage-sha", STAGE_SHA, "--authority", str(authority_path),
            "--authority-sha", authority_sha, "--release", str(release_path), "--release-sha", release_sha]


def startticks(pid):
    raw = (Path("/proc") / str(pid) / "stat").read_text(encoding="ascii")
    head, fields = raw.rsplit(") ", 1)
    require(head.startswith(str(pid) + " (") and fields.split()[0] not in {"Z", "X"},
            "OWNER_SPAWNED_BUT_IDENTITY_UNRESOLVED")
    return int(fields.split()[19])


def handoff(args, claim, guard):
    require(os.getuid() == UID and not os.environ.get("SLURM_STEP_ID"), "EXACT_PROJECT_LOGIN_HOST")
    owner = load_owner()
    check_stage(owner, guard)
    original = owner["ancestor"](OWNER_ROOT, REQUEST)
    require(original.stage_check(OWNER_ROOT)["passed"] is True, "EXACT_NATIVE_ASSETS_BEFORE_STANDBY_RELEASE")
    save = guard["save"]
    with shared_lock():
        check_stage(owner, guard)
        label, folder, worker, pci, previous = join_holder(claim, guard)
        [parent] = map(guard["fields"], guard["query"]("scontrol", "show", "job", PARENT, "-o"))
        require(owner["utc"](parent["EndTime"]) >= time.time() + 1700, "EXACT_PARENT_HEADROOM_BEFORE_HANDOFF")
        AUDIT.mkdir(mode=0o700)
        save(AUDIT / "intent.json", dict(request=REQUEST, publication=args.publication,
             claim_SHA256=args.claim_sha, standby_request=STANDBY, standby_step=STEP, prior_status=previous,
             owner_namespace=str(OWNER_ROOT), stage_SHA256=STAGE_SHA,
             runtime_manifest_SHA256=MANIFEST, repeat_authorized=False))
        accounting = guard["accounting"]

        def exact_accounting(handle):
            rows = accounting(handle)
            if handle == STEP:
                [row] = rows
                require(any(exact_holder(row, status) for status in ("RUNNING", "COMPLETED"))
                        and (claim["release_mode"] == "OWNED_TERM_ALLOWED" or row[2] == "COMPLETED"),
                        "EXACT_6342_IMMEDIATE_AUTHORITATIVE_STATE")
            return rows

        guard["accounting"] = exact_accounting
        holder = guard["release"](claim, AUDIT, label, folder, worker)
        require(exact_holder(holder, "COMPLETED"), "EXACT_ORIGINAL_6342_WORKER_RETURN_AND_C0")
        proof = physical_probe(Path(__file__).resolve(), claim["port"], pci, guard)
        require(owner["utc"](holder[8]) <= owner["utc"](proof["accounting"][7]) and
                int(proof["step"].split(".")[1]) > int(STAGE_ROW[0].split(".")[1]), "EXACT_NEW_POST_RELEASE_CHRONOLOGY")
        physical_sha = save(AUDIT / "fresh-physical.json", proof)
        require(guard["current"]() == ({}, {}), "EXACT_EMPTY_N01_BEFORE_OWNER")
        check_stage(owner, guard)
        release_path = AUDIT / "release.json"
        release_sha = save(release_path, dict(request=REQUEST, node=NODE, parent=PARENT, row=holder,
                           pci=pci, boot=proof["boot_id"], source_SHA256=physical_sha,
                           owned_worker_returned=True, independent_clean_post=True))
        authority_path = AUDIT / "authority.json"
        now = time.time()
        authority = dict(request=REQUEST, node=NODE, parent=PARENT, root_GO=True,
                         ordinary_exclusion_until_post=True, port=claim["port"], issued_epoch=now,
                         valid_through_epoch=now + 1500, stage_SHA256=STAGE_SHA,
                         source_manifest_SHA256=MANIFEST, release_SHA256=release_sha)
        original.dual_clear(authority)
        owner["placed"](authority, json.loads(release_path.read_bytes()), REQUEST, time.time())
        authority_sha = save(authority_path, authority)
        argv = owner_argv(release_path, release_sha, authority_path, authority_sha)
        save(AUDIT / "owner-intent.json", dict(request=REQUEST, authority_SHA256=authority_sha,
             release_SHA256=release_sha, argv_SHA256=sha256(json.dumps(argv).encode()).hexdigest(),
             permitted_owner_attempts=1))
    # The immutable owner rechecks placement under this same lock when it starts.
    with (AUDIT / "owner.stdout").open("xb") as out, (AUDIT / "owner.stderr").open("xb") as err:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=err, cwd="/", start_new_session=True)
    try:
        ticks = startticks(child.pid)
    except (OSError, ValueError):
        save(AUDIT / "owner-spawn-unknown.json", dict(request=REQUEST, returned_PID=child.pid,
              owner_spawned=True, identity_unresolved=True, no_replay=True))
        raise
    receipt = dict(request=REQUEST, owner_PID=child.pid, owner_startticks=ticks, owner_spawned=True,
                   physical_step=proof["step"], holder=holder, no_replay=True)
    save(AUDIT / "owner-spawn.json", receipt)
    return receipt


def main():
    os.umask(0o077)
    os.environ.update(TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="standard")
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("probe").add_argument("--port", required=True, type=int)
    for mode in ("verify-claim", "handoff"):
        child = modes.add_parser(mode)
        child.add_argument("--claim", type=Path, required=True)
        child.add_argument("--claim-sha", required=True)
        child.add_argument("--publication", required=True)
        child.add_argument("--guard", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "probe":
        value = probe_main(args.port)
    else:
        claim = validate_claim(json.loads(pinned(args.claim, args.claim_sha)), args.publication)
        guard = guard_namespace(args.guard)
        if args.mode == "handoff":
            value = handoff(args, claim, guard)
        else:
            value = dict(request=REQUEST, validated_claim_and_guard=True, scheduler_or_signal_called=False)
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
