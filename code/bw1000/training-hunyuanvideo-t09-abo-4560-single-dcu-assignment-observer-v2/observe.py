"""Observe the original compute child from the same Slurm one-DCU step."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import socket
import stat
import subprocess
import sys
import tempfile
import time

ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
PREFIX = "t09-abo-4560-single-dcu-reload-v1-"
NODE, PARENT = "f13r3n14", "1103606"
HOST_PYTHON = "/usr/local/python3.12/bin/python3"
GRES_SHA = "673eac3780b9c7da3458b89f2d07a24c967c7b862396547d43ee2d5d38eb9674"
CGROUP_SHA = "fb5eb616c063109ca6c64a016862801ce2027baa9dd6af240a3104841bc753a4"
RENDERS = tuple(f"renderD{minor}" for minor in range(128, 136))
PCI = tuple(f"0000:{bus}:00.0" for bus in ("09", "36", "55", "77", "85", "b5", "d5", "f5"))
RENDER_CORES = ("0-15", "48-63", "32-47", "16-31", "64-79", "112-127", "96-111", "80-95")
CANDIDATE_SHA = "16db134903d47f6629a1dff29dd8ef53c9218b8ffd610cf3914da971e3888ee1"
TARGET_FILES = ("ASSIGNMENT-EVIDENCE.json", "ASSIGNMENT.json", "ASSIGNMENT.SHA256")
HEX = re.compile(r"[0-9a-f]{64}")


def require(value, code):
    if not value:
        raise ValueError(code)


def digest(raw):
    return sha256(raw).hexdigest()


def stamp(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def opened_bytes(path, cap, pin=None, *, exact=None):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode), "NOT_REGULAR")
        raw = stream.read(cap + 1)
        require(0 < len(raw) <= cap and stamp(before) == stamp(os.fstat(fd)) == stamp(path.lstat())
                and (exact is None or len(raw) == exact)
                and (pin is None or digest(raw) == pin), "EXACT_STABLE_BYTES")
    return raw


def encode(row):
    return (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode()


def install_exclusive(path, raw, *, hold_link=False):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".allocation-", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(tmp, path, follow_symlinks=False)
            folder_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            try:
                os.fsync(folder_fd)
            finally:
                os.close(folder_fd)
        finally:
            if not hold_link:
                tmp.unlink()
    return tmp if hold_link else digest(raw)


def assignments(text, name):
    matches = []
    for line in text.splitlines():
        clean = line.partition("#")[0].strip()
        if "=" in clean:
            key, value = clean.split("=", 1)
            if key.strip().casefold() == name.casefold():
                matches.append(value.strip())
    return matches


def gres_files(raw, covers):
    files = []
    cores = []
    for line in raw.decode("ascii").splitlines():
        fields = shlex.split(line, comments=True)
        if not fields:
            continue
        pairs = [atom.split("=", 1) for atom in fields]
        require(all(len(item) == 2 for item in pairs), "UNSUPPORTED_GRES_SYNTAX")
        options = {key.casefold(): value for key, value in pairs}
        require(len(pairs) == len(options), "DUPLICATE_GRES_FIELDS")
        if "nodename" in options and not covers(options["nodename"]):
            continue
        name = options.get("name")
        if name not in (None, "dcu"):
            require(not any("/dev/dri/" in v for v in options.values()), "FOREIGN_GPU_RESOURCE")
            continue
        if name is None:
            require(set(options) == {"autodetect"} and options["autodetect"].casefold() == "off",
                    "UNKNOWN_GLOBAL_GRES_DIRECTIVE")
            continue
        require(set(options) == {"nodename", "name", "type", "file", "cores"} and options["type"] == "Hygon",
                "UNSUPPORTED_APPLICABLE_DCU_LINE")
        val = PurePosixPath(options["file"])
        require(str(val) == f"/dev/dri/{val.name}" and val.name in RENDERS, "EXACT_DCU_RENDER_FILE")
        files.append(val.name)
        cores.append(options["cores"])
    require(tuple(files) == RENDERS, "EXACT_ORDERED_EIGHT_DCU_FILES")
    require(tuple(cores) == RENDER_CORES, "EXACT_N14_RENDER_CORE_AFFINITY")
    return tuple(files)


def device_rules(raw):
    lines = raw.decode("ascii").splitlines()
    require(0 < len(lines) <= 4096, "DEVICE_RULE_COUNT")
    rules = []
    for line in lines:
        m = re.fullmatch(r"([abc]) (\*|0|[1-9][0-9]{0,7}):(\*|0|[1-9][0-9]{0,7}) ([rwm]{1,3})", line.strip())
        require(m is not None, "UNKNOWN_DEVICES_LIST_RULE")
        kind, major, minor, rights = m.groups()
        require(len(rights) == len(set(rights)), "DUPLICATE_RULE_ACCESS")
        require(kind != "a" or (major, minor) == ("*", "*"), "UNKNOWN_ALL_DEVICE_RULE")
        rules.append((kind, major, minor, frozenset(rights)))
    return tuple(rules)


def character_rights(rules, identity):
    major, minor = map(str, identity)
    rights = set()
    for kind, rule_major, rule_minor, access in rules:
        if kind in ("a", "c") and rule_major in ("*", major) and rule_minor in ("*", minor):
            rights.update(access)
    return rights


def allowed_gpu(raw, devices, kfd, selected):
    rules = device_rules(raw)
    require(all(not (kind == "a" or (kind == "c" and major in ("*", "226") and minor == "*"))
                for kind, major, minor, _ in rules), "UNBOUNDED_CHARACTER_DEVICE_RULE")
    require({"r", "w"} <= character_rights(rules, kfd), "KFD_RW_NOT_OBSERVED")
    selected_render = [identity for identity, name, pci in devices if pci == selected and name in RENDERS]
    require(len(selected_render) == 1 and {"r", "w"} <= character_rights(rules, selected_render[0]),
            "ASSIGNED_RENDER_RW_NOT_OBSERVED")
    require(all(pci == selected or not character_rights(rules, identity) for identity, _, pci in devices),
            "ANOTHER_PHYSICAL_GPU_PERMITTED")


def discover_drm(root=Path("/sys/class/drm")):
    devices = []
    for entry in root.iterdir():
        if not re.fullmatch(r"(?:card|renderD)[0-9]+", entry.name):
            continue
        if not (entry / "device").exists():
            require(entry.name not in RENDERS, "RENDER_DEVICE_LINK_MISSING")
            continue
        pci = (entry / "device").resolve(strict=True).name.lower()
        require(re.fullmatch(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", pci),
                "UNKNOWN_DRM_DEVICE_IDENTITY")
        raw = (entry / "dev").read_text().strip()
        require(re.fullmatch(r"226:[0-9]{1,6}", raw), "EXACT_DRM_CHARACTER_DEVICE")
        devices.append((tuple(map(int, raw.split(":"))), entry.name, pci))
    require(len({item[0] for item in devices}) == len(devices), "DUPLICATE_DRM_IDENTITY")
    return sorted(devices)


def verify_topology(devices, renders):
    by_render = {name: (identity, pci) for identity, name, pci in devices if name.startswith("renderD")}
    require(set(by_render) == set(renders), "EXACT_EIGHT_DRM_RENDER_OBJECTS")
    require(tuple(by_render[render] for render in renders) ==
            tuple(((226, 128 + offset), pci) for offset, pci in enumerate(PCI)), "EXACT_FROZEN_N14_PCI_MAPPING")


def numeric_child(child, proc=Path("/proc")):
    pid = child.pid
    require(child.poll() is None and pid > 1, "OWN_COMPUTE_CHILD_EXITED")
    process = proc / str(pid)
    raw = (process / "stat").read_text()
    prefix, _, suffix = raw.rpartition(")")
    values = suffix.split()
    require(prefix.startswith(f"{pid} (") and len(values) >= 20 and values[0] not in {"Z", "X", "x"}
            and values[1] == str(os.getpid()) and values[19].isdigit()
            and process.stat().st_uid == os.geteuid(), "EXACT_LIVE_OWN_CHILD")
    return pid, int(values[19]), (process / "cgroup").read_text()


def devices_group(text, expected_step):
    rows = []
    for line in text.splitlines():
        hierarchy, controllers, path = line.split(":", 2)
        if "devices" in controllers.split(","):
            require(hierarchy.isdecimal() and int(hierarchy) > 0, "DEVICE_CGROUP_NOT_V1")
            rows.append(path)
    require(len(rows) == 1, "EXACT_ONE_V1_DEVICES_CGROUP")
    group = PurePosixPath(rows[0])
    require(group.is_absolute() and group.as_posix() == rows[0] and ".." not in group.parts
            and {"job_" + PARENT, "step_" + expected_step} <= set(group.parts),
            "DEVICE_CGROUP_NOT_EXACT_NUMBERED_STEP")
    return group


def rule_path(mountinfo, group):
    matches = []
    for line in mountinfo.splitlines():
        left, right = line.split(" - ", 1)
        heading, flags = left.split(), right.split()
        if flags[0] == "cgroup" and "devices" in flags[2].split(","):
            require(len(heading) >= 6 and all("\\" not in path for path in heading[3:5]),
                    "UNSUPPORTED_DEVICES_MOUNT_ESCAPE")
            root, point = map(PurePosixPath, heading[3:5])
            require(root.is_absolute() and point.is_absolute() and not ({".."} & set(root.parts + point.parts)),
                    "INVALID_DEVICE_MOUNT_ROOT")
            if group.is_relative_to(root):
                matches.append((str(point / group.relative_to(root) / "devices.list"), int(heading[0])))
    require(len(matches) == 1, "AMBIGUOUS_V1_DEVICES_MOUNT")
    return Path(matches[0][0]), matches[0][1]


def read_rules(path, mount_id):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as stream:
        info = Path(f"/proc/self/fdinfo/{fd}").read_text()
        ids = re.findall(r"^mnt_id:\s*([0-9]+)$", info, re.M)
        before = os.fstat(fd)
        raw = stream.read(65537)
        require(stat.S_ISREG(before.st_mode) and ids == [str(mount_id)] and 0 < len(raw) <= 65536
                and stamp(before) == stamp(os.fstat(fd)) == stamp(path.lstat()), "EFFECTIVE_DEVICES_LIST_FD")
    return raw


def query(*args):
    done = subprocess.run(args, capture_output=True, check=True, timeout=4, env=dict(os.environ, TZ="UTC", LC_ALL="C"))
    require(len(done.stdout) < 2 << 20 and len(done.stderr) < 65536, "BOUNDED_SCONTROL_RESULT")
    return done.stdout.decode("ascii").splitlines()


def controller(handle, label):
    rows = []
    for line in query("scontrol", "show", "step", handle, "--oneliner"):
        fields = dict(value.split("=", 1) for value in line.split() if "=" in value)
        if fields.get("StepId") == handle:
            rows.append(fields)
    require(len(rows) == 1, "EXACT_CHILD_SLURM_STEP")
    row = rows[0]
    tres = row.get("TRES", row.get("AllocTRES", "")).split(",")
    require(row.get("Name", row.get("JobName")) == label and row["State"] == "RUNNING" and row["NodeList"] == NODE
            and len(tres) == 4 and any(set(tres) == {"cpu=8", "node=1", "gres/dcu=1", memory}
                                      for memory in ("mem=64000M", "mem=62.50G")), "EXACT_CHILD_ONE_DCU_STEP")
    return row


def asset_bindings():
    base = Path(os.environ.get("SLURM_CONF", "/etc/slurm/slurm.conf"))
    require(base.is_absolute() and base.name == "slurm.conf", "EXACT_SLURM_LOCAL_CONFIG_ROUTE")
    gres = opened_bytes(base.with_name("gres.conf"), 90705, GRES_SHA, exact=90705)
    conf = opened_bytes(base.with_name("cgroup.conf"), 65536, CGROUP_SHA)
    require([s.casefold() for s in assignments(conf.decode("ascii"), "ConstrainDevices")] == ["yes"],
            "CONSTRAIN_DEVICES_NOT_EXACT")
    memo = {}

    def covers(nodelist):
        require(re.fullmatch(r"[0-9a-zA-Z_\[\],.-]{1,8192}", nodelist), "UNSAFE_GRES_NODESET")
        if nodelist not in memo:
            memo[nodelist] = query("scontrol", "show", "hostnames", nodelist)
            require(memo[nodelist], "EMPTY_GRES_NODESET")
        return NODE in memo[nodelist]

    renders = gres_files(gres, covers)
    devices = discover_drm()
    verify_topology(devices, renders)
    return renders, devices



def observe(child, here, args, intent, renders, devices, boot, index, step, deadline):
    marker = here / "awaiting-assignment.json"
    while not marker.exists() and time.monotonic() < deadline:
        require(child.poll() is None, "COMPUTE_EXITED_BEFORE_HANDSHAKE")
        time.sleep(0.05)
    first = numeric_child(child)
    status = json.loads(opened_bytes(marker, 8192))
    require(status == {"request": args.request, "step": PARENT + "." + step, "node": NODE,
                       "intent_SHA256": args.intent_sha, "slurm_index": str(index)}, "EXACT_CHILD_HANDSHAKE")
    group = devices_group(first[2], step)
    require(devices_group(Path("/proc/self/cgroup").read_text(), step) == group,
            "OBSERVER_AND_CHILD_DEVICES_CGROUP_DIFFER")
    path, mount = rule_path(Path("/proc/self/mountinfo").read_text(), group)
    raw = read_rules(path, mount)
    kfd = Path("/dev/kfd").lstat()
    require(stat.S_ISCHR(kfd.st_mode), "KFD_NOT_CHARACTER_DEVICE")
    selected = PCI[index]
    allowed_gpu(raw, devices, (os.major(kfd.st_rdev), os.minor(kfd.st_rdev)), selected)
    row = controller(PARENT + "." + step, PREFIX + args.request[:12])
    require(numeric_child(child) == first and read_rules(path, mount) == raw
            and Path("/proc/sys/kernel/random/boot_id").read_text().strip() == boot
            and time.monotonic() < deadline and 0 <= time.time() - intent["issued_epoch"] <= 65,
            "ALLOCATION_IDENTITY_OR_EXPIRY_CHANGED")

    key = dict(request=args.request, step=PARENT + "." + step, node=NODE, boot_id=boot,
               index=str(index), pci=selected, render=renders[index])
    evidence = {**key, "allowed_GPU_PCIs": [selected], "effective_kernel_rule_verified": True,
                "configured_scheduler_mapping_verified": True,
                "pid": first[0], "startticks": first[1], "PPID": os.getpid(), "device_mount_id": mount,
                "devices_cgroup_SHA256": digest(str(group).encode()), "devices_list_SHA256": digest(raw),
                "gres_conf_SHA256": GRES_SHA, "cgroup_conf_SHA256": CGROUP_SHA,
                "raw_TRES": row.get("TRES", row.get("AllocTRES"))}
    evidence_pin = digest(encode(evidence))
    grant = {**key, "kernel_device_rules_verified": True, "configured_gres_binding_verified": True,
             "independent_evidence_SHA256": evidence_pin, "observed_epoch": time.time(),
             "same_boot_clean_preflight_SHA256": intent["preflight_SHA256"], "intent_SHA256": args.intent_sha}
    install_exclusive(here / TARGET_FILES[0], encode(evidence))
    grant_pin = install_exclusive(here / TARGET_FILES[1], encode(grant))
    require(numeric_child(child) == first and read_rules(path, mount) == raw
            and time.monotonic() < deadline and 0 <= time.time() - intent["issued_epoch"] <= 65,
            "ALLOCATION_CHANGED_BEFORE_GRANT")
    parked = install_exclusive(here / TARGET_FILES[2], (grant_pin + "\n").encode(), hold_link=True)
    return grant_pin, parked


def run(args):
    require(re.fullmatch("[0-9a-f]{32}", args.request) and HEX.fullmatch(args.intent_sha),
            "EXACT_ONCE_ARGUMENTS")
    here = ROOT / "incoming" / (PREFIX + args.request)
    need_mode = here.lstat()
    require(stat.S_ISDIR(need_mode.st_mode) and need_mode.st_uid == os.geteuid()
            and stat.S_IMODE(need_mode.st_mode) == 0o700, "EXACT_PRIVATE_SCOPE_DIR")
    intent = json.loads(opened_bytes(here / "GPU_INTENT.json", 8192, args.intent_sha))
    label = PREFIX + args.request[:12]
    require(intent["request"] == args.request and intent["label"] == label
            and intent["manifest_SHA256"] == CANDIDATE_SHA and intent["root_GPU_GO"] is True
            and intent["resources"] == {"CPU": 8, "memory_MiB": 64000, "DCU": 1}
            and HEX.fullmatch(intent["preflight_SHA256"])
            and 0 <= time.time() - intent["issued_epoch"] <= 65, "EXACT_FRESH_ROOT_INTENT")
    require(not any(os.path.lexists(here / file) for file in (*TARGET_FILES, "awaiting-assignment.json",
                     "compute-gate.json", "result.json", "observer-intent.json")), "OVERLAP_OR_REPLAY")
    step = os.environ.get("SLURM_STEP_ID", "")
    index = os.environ.get("SLURM_STEP_GPUS", "")
    require(os.environ.get("SLURM_JOB_ID") == PARENT and re.fullmatch(r"0|[1-9][0-9]*", step)
            and socket.gethostname().split(".")[0] == NODE and re.fullmatch(r"[0-7]", index)
            and os.environ.get("SLURM_GPUS_ON_NODE") == "1", "EXACT_NUMERIC_SINGLETON_ENV")
    controller(PARENT + "." + step, label)
    devices_group(Path("/proc/self/cgroup").read_text(), step)
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    pre = json.loads(opened_bytes(here / "independent-preflight.json", 16384, intent["preflight_SHA256"]))
    require(pre["request"] == args.request and pre["node"] == NODE and pre["boot_id"] == boot
            and sorted(pre["pci"]) == sorted(PCI) and pre["kfd_holder_count"] == 0
            and pre["full_fd_inventory_performed"] is True, "EXACT_SAME_BOOT_CLEAN_PREFLIGHT")
    renders, devices = asset_bindings()
    sources = json.loads(opened_bytes(here / "src/SOURCE.json", 65536, CANDIDATE_SHA))["files"]
    for name, member in sources.items():
        require(re.fullmatch(r"[a-z_]+\.py", name), "EXACT_SOURCE_MEMBER_NAME")
        opened_bytes(here / "src" / name, member["bytes"], member["SHA256"], exact=member["bytes"])
    require(0 <= time.time() - intent["issued_epoch"] <= 60, "ROOT_INTENT_EXPIRED_BEFORE_CHILD")
    install_exclusive(here / "observer-intent.json", encode({"request": args.request, "step": PARENT + "." + step,
                      "intent_SHA256": args.intent_sha, "no_replay": True}))
    command = [HOST_PYTHON, "-B", str(here / "src/compute.py"), "compute", "--request", args.request,
               "--manifest", CANDIDATE_SHA, "--intent-sha", args.intent_sha]
    with ExitStack() as stack:
        stdout = stack.enter_context((here / "observer-child.stdout.private").open("xb"))
        stderr = stack.enter_context((here / "observer-child.stderr.private").open("xb"))
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
        try:
            grant_pin, parked = observe(child, here, args, intent, renders, devices, boot, int(index), step,
                                        time.monotonic() + 32)
        except (ValueError, OSError, subprocess.SubprocessError, TypeError, KeyError) as error:
            try:
                rc = child.wait(timeout=37)
            except subprocess.TimeoutExpired:
                rc = None
            detail = str(error)
            install_exclusive(here / "observer-failure.json", encode({"request": args.request,
                "step": PARENT + "." + step, "child_rc": rc, "type": type(error).__name__,
                "code": detail if re.fullmatch("[A-Z0-9_]{1,100}", detail) else None,
                "message_SHA256": digest(detail.encode("utf8", "replace")),
                "grant_visible": (here / TARGET_FILES[2]).is_file()}))
            return 2
        rc = child.wait()
        # Dropping the other link changes inode ctime. Do it only after the reader has exited.
        final = here / TARGET_FILES[2]
        require(not parked.is_symlink() and not final.is_symlink()
                and stamp(parked.lstat()) == stamp(final.lstat()), "PARKED_GRANT_LINK_CHANGED")
        parked.unlink()
    install_exclusive(here / "observer-result.json", encode({"request": args.request,
                      "step": PARENT + "." + step, "child_rc": rc, "assignment_SHA256": grant_pin,
                      "gpu_compared_only_by_worker": True}))
    return rc


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--request", required=True)
    cli.add_argument("--intent-sha", required=True)
    os.umask(0o077)
    raise SystemExit(run(cli.parse_args()))
