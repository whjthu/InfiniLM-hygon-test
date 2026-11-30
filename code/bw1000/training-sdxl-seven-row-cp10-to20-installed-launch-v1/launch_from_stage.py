"""Bound HOST bridge for the exact installed SDXL CP10 to CP20 run."""
from base64 import b64decode, b64encode
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time
from types import ModuleType

ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
INSTALL_REQUEST = "c77155d3620b467ea9bf6d80685e702d"
STAGE = ROOT / "incoming" / ("sdxl-seven-native-cp10to20-input-rows-source-" + INSTALL_REQUEST)
FULL = "d2eadca8d2caf3256b41498a8d53b2c0750ab91e4534e677fb9d95b669c75712"
SEVEN = "800de6fdd10fc97860eb43a2c0cf822133688b449b2bae621be74b69da33c7a0"
SOURCE_PUBLICATION = "66e2cc65d0b2ec26b603cb2edd14e473735643f6"
OLD_CLAIM = "672476420a3128a90f22b0fe953e9dd7f9b6d1b64f77154e45a7928a9529619b"
ARCHIVE_SHA = "c31d3f268b159689accfed609a4deae241fc9b4d1545ab542f3aaa847867eb4c"
NODE, PARENT, UID = "f13r1n19", "1103606", 154459
ORIGINAL = "ca9dab66b1504d869c9facdce00e8495"
ORIGINAL_GPU = ["1103606.5780", "sdxl-seven-full25-ca9dab66b150", "COMPLETED", "0:0", "192", NODE,
                "cpu=8,gres/dcu=1,mem=62.50G,node=1", "2026-11-29T21:32:55", "2026-11-29T21:36:07"]
VACANT_HOLDER = ["1103606.5974", "training80-dcu-standby-b6884187ef51-f13r1n19", "COMPLETED", "0:0", "10525", NODE,
                 "cpu=8,gres/dcu=8,mem=16G,node=1", "2026-11-30T05:36:04", "2026-11-30T08:31:29"]
PREVIOUS_SCOPE = "b30dfc2150104bc498d6933df6140262"
PREVIOUS_CARRIER = "a57a10e85cf54d788bd4751e61741084"
OBSERVER = ["1103606.5975", "training80-long-busy-1c190ebcaa09464a88955a87ccb56db2-1103606", "COMPLETED", "0:0", "3601",
            "f12r2n[11-13],f13r1n[01-05,07-15,17-20],f13r2n[01-11],f13r3n[13-14],f13r4n[05-09]",
            "cpu=39,mem=9984M,node=39", "2026-11-30T05:52:42", "2026-11-30T06:52:43"]
AUX = {"base_owner.py", "placement.py", "device.py"}
SOURCE = AUX | {"owner.py", "run.py", "derive.py", "input_binding.py", "compare_cp20.py", "stop_at_20.py", "archive.json"}
ORIGINAL_ROSTERS = {"user_hold": "635fa28e259d3900dcdaac3c9aad0131bc45c449a3e6631962d238e97201ff9e",
           "infiniops_hold": "65437bf88dc7a78adc8f50891eeac7638b248f07d79fc8da5c1fdf0eb623ff45",
           "ordinary_roster": "7c34e3cdfa361b2f46338aeb70ee6c43584d33549fd093621e44d78226995cf7"}
ROSTERS = {**ORIGINAL_ROSTERS, "user_hold": "96b757b338e00c80c092ccc67550355bc6f15986ada79d0d0420a3c9e79155c5"}
BLOCK = {INSTALL_REQUEST, ORIGINAL, PREVIOUS_SCOPE, PREVIOUS_CARRIER,
         "863f6e87abc54653a1815329c8045aea", "b0f6ef22b7d34daaa1a1d59b641d371f"}
RESOURCES = {"CPU": 8, "dcu": 1, "memory_MiB": 64000, "slurm_seconds": 1800}
PRE_POST = {"CPU": 2, "dcu": 0, "memory_MiB": 2048, "slurm_seconds": 60}
HEX = re.compile("[0-9a-f]{64}")
STEP = re.compile(r"1103606\.(\d+)")
COLUMNS = "JobIDRaw,JobName%120,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End"
CACHE = "results/sdxl-seven-row-native-ingress-b1bf4d4ebb02481c876ae3b3e9dec476/input.json"


def need(ok, code):
    if not ok:
        raise ValueError(code)


def hash_bytes(raw):
    return sha256(raw).hexdigest()


def wire(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False) + "\n").encode()


def read(path, cap, digest=None):
    before = path.lstat()
    need(path.resolve(strict=True) == path and stat.S_ISREG(before.st_mode) and 0 < before.st_size <= cap,
         "EXACT_BOUNDED_CANONICAL_FILE")
    stamp = lambda f: (f.st_dev, f.st_ino, f.st_size, f.st_mtime_ns, f.st_ctime_ns)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), "rb") as stream:
        opened = os.fstat(stream.fileno())
        body = stream.read(cap + 1)
        final = os.fstat(stream.fileno())
    need(stamp(before) == stamp(opened) == stamp(final) == stamp(path.lstat()) and len(body) == before.st_size and
         (digest is None or digest == hash_bytes(body)), "EXACT_FILE_HASH_AND_STABLE_IDENTITY")
    return body


def read_stage(staged, read_file=read):
    raw = read_file(staged / "FULL_SOURCE_FILES.json", 16384, FULL)
    document = json.loads(raw)
    book = document["files"] if set(document) == {"files"} else document
    need(set(book) == SOURCE, "EXACT_INSTALLED_TEN_SOURCE_MEMBERS")
    previous = json.loads(read_file(staged / "SOURCE_FILES.json", 16384, SEVEN))
    need(previous == {name: book[name] for name in SOURCE - AUX}, "EXACT_INSTALLED_SEVEN_SOURCE_MEMBERS")
    files = {}
    for name, stamp in sorted(book.items()):
        need(set(stamp) == {"bytes", "SHA256"} and type(stamp["bytes"]) is int and
             0 < stamp["bytes"] <= 256 << 10 and HEX.fullmatch(stamp["SHA256"]), "EXACT_SOURCE_MEMBER_EXTENT")
        raw = read_file(staged / name, stamp["bytes"], stamp["SHA256"])
        need(len(raw) == stamp["bytes"], "EXACT_SOURCE_MEMBER_LENGTH")
        files[name] = raw
    evidence = json.loads(files["archive.json"])
    need(evidence["owner_passed"] is True and evidence["slurm"]["timezone"] == "UTC" and
         evidence["slurm"]["rows"][1] == ORIGINAL_GPU and evidence["native_result"]["continuous_updates"] == 25 and
         evidence["native_result"]["input_rows"] == 7, "EXACT_ORIGINAL_NATIVE_CP10_LINEAGE")
    return files, book


def decode(payload, key):
    return b64decode(payload[key], validate=True)


def claim_inputs(payload, now):
    need(set(payload) == {"old_claim", "user_hold", "infiniops_hold", "ordinary_roster",
                          "admission", "admission_SHA256", "publication"}, "EXACT_CARRIER_INPUT_SCHEMA")
    original = decode(payload, "old_claim")
    admission = decode(payload, "admission")
    need(hash_bytes(original) == OLD_CLAIM and hash_bytes(admission) == payload["admission_SHA256"] and
         re.fullmatch("[0-9a-f]{40}", payload["publication"]), "EXACT_BOUND_CLAIM_AND_PUBLICATION")
    old, grant = json.loads(original), json.loads(admission)
    need(old["request"] == ORIGINAL and old["resources"] == RESOURCES and old["root_pre_post"] == PRE_POST and
         {key: old[key] for key in ORIGINAL_ROSTERS} == ORIGINAL_ROSTERS, "EXACT_WORKING_5780_RECIPE_AND_EXCLUSIONS")
    fields = {"schema", "request", "transport_request", "parent", "node", "stage_request", "stage_manifest_SHA256",
              "source_publication", "source_archive_SHA256", "GPU_GO", "ordinary_excluded", "no_signal",
              "one_attempt", "issued_epoch", "holder_terminal", "root_approved"}
    request, transport, stamp = grant["request"], grant["transport_request"], grant["issued_epoch"]
    need(set(grant) == fields and grant["schema"] == "bw1000.sdxl.seven_cp10to20.installed_owner_grant.v1" and
         all(re.fullmatch("[0-9a-f]{32}", key) and key not in BLOCK for key in (request, transport)) and
         request != transport and grant["parent"] == PARENT and grant["node"] == NODE and
         grant["stage_request"] == INSTALL_REQUEST and grant["stage_manifest_SHA256"] == FULL and
         grant["source_publication"] == SOURCE_PUBLICATION and grant["source_archive_SHA256"] == ARCHIVE_SHA and
         grant["GPU_GO"] is grant["ordinary_excluded"] is grant["no_signal"] is grant["one_attempt"] is
         grant["root_approved"] is True and type(stamp) in (int, float) and math.isfinite(stamp) and
         0 <= now - stamp <= 65 and grant["holder_terminal"] == VACANT_HOLDER,
         "EXACT_ROOT_NEWLY_APPROVED_ONCE_NATURAL_VACANCY")
    for name, wanted in ROSTERS.items():
        raw = decode(payload, name)
        need(hash_bytes(raw) == wanted, "EXACT_FROZEN_PROTECTION_ROSTER")
        value = json.loads(raw)
        nodes = value["nodes"] if name != "ordinary_roster" else [p["predecessor"]["node"] for p in value["policies"]]
        need(NODE not in nodes, "NODE_PROTECTED_OR_ORDINARY_ROLLOVER")
    return old, grant


def owner_ticket(old, grant, source):
    ticket = {**old, **ROSTERS}
    ticket.update(schema="bw1000.sdxl.seven_row_native_cp10_to20.v1",
                  request=grant["request"], transport=grant["transport_request"], planned_updates=10,
                  resume_from=10, continuous_updates=0, resumed_updates=10, final_step=20, source=source)
    return ticket


def query(argv):
    result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=8,
                            env=dict(os.environ, TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="standard"))
    need(len(result.stdout) <= 4 << 20, "BOUNDED_SCHEDULER_OUTPUT")
    return result.stdout.decode().strip()


def field_map(line):
    parts = [item.split("=", 1) for item in line.split() if "=" in item]
    result = dict(parts)
    need(len(result) == len(parts), "EXACT_UNIQUE_SLURM_FIELDS")
    return result


def expand(value, run):
    if re.fullmatch(r"f\d+r\d+n\d+", value):
        return {value}
    need(re.fullmatch(r"[a-zA-Z0-9,\[\]-]+", value) and value not in {"None", "Unknown", "N-A"},
         "EXACT_NUMBERED_NODE_MEMBERSHIP")
    names = run(["scontrol", "show", "hostnames", value]).splitlines()
    need(names and len(set(names)) == len(names) and all(re.fullmatch(r"f\d+r\d+n\d+", item) for item in names),
         "EXACT_EXPANDED_SLURM_NODES")
    return set(names)


def epoch(value):
    need(re.fullmatch(r"\d\d\d\d-\d\d-\d\dT\d\d:\d\d:\d\d", value), "EXACT_UTC_SCHEDULER_TIME")
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp()


def live(request, clock=time.time, run=query):
    parents = {}
    for allocation in (PARENT, "1194900"):
        lines = run(["scontrol", "show", "job", allocation, "-o"]).splitlines()
        need(len(lines) == 1, "EXACT_ALLOCATION_CONTROLLER_ROW")
        row = field_map(lines[0])
        nodes = expand(row["NodeList"], run)
        need(row["JobId"] == allocation and row["JobState"] == "RUNNING" and
             row["UserId"].endswith(f"({UID})") and row["NumNodes"] == "40" and len(nodes) == 40 and
             epoch(row["EndTime"]) >= clock() + 1980, "EXACT_LIVE_FULL_PARENT_OWNERSHIP")
        parents[allocation] = nodes
    need(NODE in parents[PARENT] and NODE not in parents["1194900"] and
         not parents[PARENT] & parents["1194900"], "EXACT_NONOVERLAPPING_N19_PARENT")

    for line in run(["squeue", "--steps", "-h", "-j", PARENT, "-o", "%i|%N"]).splitlines():
        step, placement = line.split("|")
        if step in (PARENT + ".batch", PARENT + ".extern"):
            continue
        need(STEP.fullmatch(step) and NODE not in expand(placement, run), "EXACT_EMPTY_TARGET_SQUEUE")
    for line in run(["scontrol", "show", "step", PARENT, "--oneliner"]).splitlines():
        data = field_map(line)
        step = data["StepId"]
        if step in (PARENT + ".batch", PARENT + ".extern"):
            continue
        need(STEP.fullmatch(step), "EXACT_TYPED_CONTROLLER_STEP")
        if NODE in expand(data["NodeList"], run):
            need(data["State"] in {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY"},
                 "EXACT_EMPTY_TARGET_CONTROLLER")
    def rows(ids):
        views = run(["sacct", "-nP", "-j", ids, "-S", "2026-11-29T00:00:00", "-o", COLUMNS]).splitlines()
        result = [line.split("|") for line in views]
        need(len(result) <= 18000 and all(len(row) == 9 for row in result), "EXACT_NINE_COLUMN_UTC_ACCOUNTING")
        return result

    bound = rows(ORIGINAL_GPU[0] + "," + VACANT_HOLDER[0])
    need(sorted(bound) == sorted([ORIGINAL_GPU, VACANT_HOLDER]), "EXACT_ORIGINAL_TRAIN_AND_NATURAL_TERMINAL")
    now = clock()
    need(0 <= now - epoch(VACANT_HOLDER[8]), "EXACT_HOLDER_ORIGINAL_CLOSED")
    label = "sdxl-seven-cp10to20-" + request[:12]
    views = rows(PARENT)
    need([row for row in views if row[0] == VACANT_HOLDER[0]] == [VACANT_HOLDER],
         "EXACT_MATCHING_LIVE_TERMINAL_ROW")
    need([row for row in views if row[0] == OBSERVER[0]] == [OBSERVER],
         "EXACT_CLOSED_ORIGINAL_ZERO_GRES_FLEET_OBSERVER")
    seen = set()
    for row in views:
        need(row[1] not in {label, label + "-rootpre", label + "-rootpost"}, "NO_EXISTING_TRAINING_PHASE_LABEL")
        match = STEP.fullmatch(row[0])
        if match is None or int(match[1]) <= 5974:
            continue
        need(row[0] not in seen, "NO_DUPLICATE_NEW_NUMBERED_ROW")
        seen.add(row[0])
        nodes = expand(row[5], run)
        if NODE not in nodes:
            continue
        if row == OBSERVER:
            need(len(nodes) == 39 and nodes <= parents[PARENT] and
                 epoch(row[8]) <= epoch(VACANT_HOLDER[8]), "EXACT_FLEET_OBSERVER_BEFORE_NODE_RELEASE")
            continue
        fields = [part.split("=", 1) for part in row[6].split(",")]
        tres = dict(fields)
        need(len(fields) == len(tres) == 3 and set(tres) == {"cpu", "mem", "node"} and tres["node"] == "1" and
             row[2:4] == ["COMPLETED", "0:0"] and row[4].isdigit() and
             epoch(VACANT_HOLDER[8]) <= epoch(row[7]) <= epoch(row[8]) <= now + 1 and
             abs(epoch(row[8]) - epoch(row[7]) - int(row[4])) <= 1, "NO_LATER_GPU_OR_UNSETTLED_TARGET_STEP")
    return {"node": NODE, "parent": PARENT, "original_gpu": ORIGINAL_GPU[0], "natural_holder": VACANT_HOLDER[0],
            "measured_empty": True, "checked_epoch": now}


def exclusive(path, record):
    with path.open("xb") as stream:
        stream.write(wire(record))
        stream.flush()
        os.fsync(stream.fileno())


def launch(payload):
    import fcntl

    need(sys.platform == "linux" and os.geteuid() == UID, "EXACT_PROJECT_LOGIN_HOST_UID")
    old, grant = claim_inputs(payload, time.time())
    need(grant["transport_request"] == REQUEST, "EXACT_AUTHENTICATED_TRANSPORT_REQUEST")
    request = grant["request"]
    files, book = read_stage(STAGE)
    need(all(hash_bytes(files[name]) == old["source"][name] for name in AUX), "EXACT_EXISTING_5780_MAIN_OWNER_COMPANIONS")
    source = {name: stamp["SHA256"] for name, stamp in book.items()}
    ticket = owner_ticket(old, grant, source)
    raw_ticket = wire(ticket)
    pkg = {key: payload[key] for key in ROSTERS}
    pkg.update(claim=b64encode(raw_ticket).decode("ascii"),
               files={name: b64encode(raw).decode("ascii") for name, raw in files.items()})
    need(hash_bytes(read(ROOT / CACHE, 128 << 10, old["input_receipt_SHA256"])) ==
         old["input_receipt_SHA256"], "EXACT_ORIGINAL_SEVEN_INPUT_RECEIPT")
    owner = ModuleType("installed_sdxl_cp10to20_owner")
    owner.__file__ = str(STAGE / "owner.py")
    exec(compile(files["owner.py"], owner.__file__, "exec"), owner.__dict__)
    owner.verify_image(ticket)
    scope = owner.scope_path(request)
    intent_dir = ROOT / "results" / ("sdxl-cp10to20-installed-owner-once-" + INSTALL_REQUEST)
    lock = ROOT / "results/.training80-dcu-standby.lock"
    fd = os.open(lock, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        opened, listed = os.fstat(fd), lock.lstat()
        need(stat.S_ISREG(opened.st_mode) and opened.st_uid == UID and
             (opened.st_dev, opened.st_ino) == (listed.st_dev, listed.st_ino), "EXACT_SHARED_STANDBY_LOCK")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(not os.path.lexists(scope) and not os.path.lexists(intent_dir), "EXACT_ORIGINAL_UNUSED_OWNER_AND_STAGE")
        need(not os.path.lexists(owner.scope_path(PREVIOUS_SCOPE)), "EXACT_PREVIOUS_OWNER_PROVEN_UNSTARTED")
        placement = live(request)
        claim_inputs(payload, time.time())
        intent_dir.mkdir(mode=0o700)
        identity = {"request": request, "transport_request": grant["transport_request"],
                    "manifest_SHA256": FULL, "native_claim_SHA256": hash_bytes(raw_ticket),
                    "root_admission_SHA256": payload["admission_SHA256"], "publication": payload["publication"]}
        exclusive(intent_dir / "launch-intent.json", {**identity, "placement": placement, "replay_allowed": False})
        try:
            outcome = owner.launch_owner(pkg, identity["native_claim_SHA256"], payload["publication"])
        except BaseException as error:
            failure = {"kind": "NATIVE_OWNER_INVOKED_OUTCOME_UNKNOWN", "replay_allowed": False,
                       "error_type": type(error).__name__, "error_SHA256": hash_bytes(str(error).encode())}
            exclusive(intent_dir / "launch-outcome.json", {**identity, **failure})
            return {**identity, **failure}
        need(outcome["training_request"] == request and type(outcome["pid"]) is int and outcome["pid"] > 1 and
             type(outcome["startticks"]) is int and outcome["startticks"] > 0, "EXACT_ORIGINAL_OWNER_STARTED")
        observed = {**identity, "kind": "ORIGINAL_OWNER_STARTED", "owner": outcome, "native_outcome_pending": True}
        exclusive(intent_dir / "launch-outcome.json", observed)
        return observed
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        result = launch(json.load(sys.stdin))
        print(wire({**result, "training_request": result["request"], "request": REQUEST}).decode(),
              end="", flush=True)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        reason = str(exc)
        print(wire({"request": REQUEST, "kind": "BRIDGE_REJECTED_OR_REQUIRE_RECONCILIATION",
                    "error_type": type(exc).__name__, "reason_code": reason if re.fullmatch("[A-Z_0-9]{5,100}", reason) else None,
                    "error_SHA256": hash_bytes(reason.encode()), "replay_allowed": False}).decode(),
              end="", flush=True)
