"""Admit the qualified Gemma VizWiz checkpoint continuation on its owned node."""

import base64
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import stat
import subprocess
import sys
import time


RESULTS = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014/results")
HOST = "/usr/local/python3.12/bin/python3"
PARENT, NODE, UID = "1103606", "f13r1n12", 154459
REQUEST = "2dbb8b337920415c87249f7a045df4b4"
PREVIEW = "7a1b024dd656457d804960f5f98b9f1d"
CHECKED_SOURCE = RESULTS / "gemma-vizwiz-cp5-disabled-preview-source-6813ab255bbe42e781eebcf7a3642fc6"
CHECKED_MANIFEST = "fa17bba75c3c5905b03b0edb2f82da28dbd87a2c31ba6080031e5037065a2603"
GUARD_SHA = "af9ecf3353272334289024dc615a63802181531fcb70086f92a78f4ba6d7907c"
ALIAS = RESULTS / "training-gemma-vizwiz-cp4-launch-1244186b456f476fb50a06dfebafc6d6/alias-proof.json"
ALIAS_SHA = "3470ee046d5f83f55690eb7c9ca89592ce3fd0b928be2cac4fafb3bd0fe6bd60"
OVERLAY_SHA = "f0026d88fa1bfd3454401e5ed65f98308d0054023444da07484ac8c74457f71c"
BINDING_SHA = "3d0e49657034985224fbd123e7f3392ddd6951a4cf7963629008c7ea2535dbb1"
ACTIVATION_STATE = "SOLE_ROOT_AFTER_CP5_INPUT_FREEZE_CURRENT_N12_OWNER_AND_ZERO_GRES"
SOURCE_MODULES = ("submission", "expected", "worker")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def pin(raw):
    return sha256(raw).hexdigest()


def wire(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def read(path, expected=None, limit=256 << 10):
    info = path.lstat()
    need(path.resolve() == path and stat.S_ISREG(info.st_mode) and info.st_uid == UID and
         not stat.S_IMODE(info.st_mode) & 0o022 and 0 < info.st_size <= limit, "EXACT_OWNED_WITNESS_FILE")
    raw = path.read_bytes()
    need(len(raw) == info.st_size and (expected is None or pin(raw) == expected), "EXACT_WITNESS_DIGEST")
    return raw


def write(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return pin(raw)


def active_source(stage, publication):
    manifest = json.loads(read(CHECKED_SOURCE / "SOURCE_FILES.json", CHECKED_MANIFEST))
    paths = {name: read(CHECKED_SOURCE / name, metadata["SHA256"]) for name, metadata in manifest.items()}
    need(all(len(paths[name]) == ref["bytes"] for name, ref in manifest.items()), "EXACT_SOURCE_EXTENT")
    approval = dict(request=REQUEST, node=NODE, parent=PARENT, root_GO=True, state=ACTIVATION_STATE,
                    source_publication=publication)
    host = paths["keeper.py"]
    anchor = b"OPAQUE_ACTIVATION = None\n"
    need(host.count(anchor) == 1, "EXACT_DISABLED_ACTIVATION_ANCHOR")
    host = host.replace(anchor, ("OPAQUE_ACTIVATION = " + repr(approval) + "\n").encode())
    compile(host, "keeper.py", "exec")
    paths["keeper.py"] = host
    manifest["keeper.py"] = dict(bytes=len(host), SHA256=pin(host))
    stage.mkdir(mode=0o700)
    for name, data in paths.items():
        dest = stage / name
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write(dest, data)
    return write(stage / "SOURCE_FILES.json", wire(manifest))


def guard_namespace(raw):
    need(pin(raw) == GUARD_SHA, "EXACT_PUBLISHED_HANDOFF_GUARD")
    namespace = {"__name__": "_owned_vizwiz_handoff"}
    shared = raw.decode().split("def confirm_existing_release(", 1)[0]
    compile_guard = compile(shared, "<frozen standby handoff>", "exec")
    exec(compile_guard, namespace)
    namespace.update(PARENT=PARENT, NODE=NODE)
    return namespace


def run(packet, transport):
    os.umask(0o077)
    os.environ.update(TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="standard")
    need(os.geteuid() == UID and "SLURM_STEP_ID" not in os.environ, "EXACT_OWNED_LOGIN_CONTEXT")
    raw_claim = base64.b64decode(packet["claim"], validate=True)
    claim = json.loads(raw_claim)
    publication = packet["publication"]
    need(re.fullmatch("[a-f0-9]{40}", publication) and re.fullmatch("[a-f0-9]{32}", transport) and
         (claim["request"], claim["parent"], claim["node"], claim["production_GO"]) ==
         (REQUEST, PARENT, NODE, True), "EXACT_PUBLISHED_CP5_SCOPE")
    step = claim["standby_step"]
    need(re.fullmatch(r"1103606\.\d+", step) and re.fullmatch("[a-f0-9]{32}", claim["standby_request"]),
         "EXACT_NUMBERED_STANDBY")
    guard = guard_namespace(base64.b64decode(packet["guard"], validate=True))
    expected_label, folder, worker, pci = guard["verify_holder"](claim)
    files = dict(submission=folder.parent / "submission-receipt.json",
                 **{name: folder / (name + ".json") for name in ("expected", "worker", "submit")})
    need(set(claim["holder_pins"]) == set(files), "EXACT_STANDBY_WITNESS_MEMBERS")
    for key, path in files.items():
        read(path, claim["holder_pins"][key])
    read(ALIAS, ALIAS_SHA)
    preview = RESULTS / ("training-gemma-vizwiz-cp5-resume5-" + PREVIEW) / "independent-overlay-proof.json"
    proof = json.loads(read(preview, OVERLAY_SHA))
    binding = RESULTS / ("vizwiz-cp4-resume5-inputs-" + REQUEST) / "binding.json"
    read(binding, BINDING_SHA)
    root = RESULTS / ("training-gemma-vizwiz-cp5-resume5-" + REQUEST)
    authority = root.with_name(root.name + "-authority")
    audit = RESULTS / ("training-gemma-vizwiz-cp5-launch-" + REQUEST)
    staged = RESULTS / ("training-gemma-vizwiz-cp5-active-source-" + transport)
    manifest = active_source(staged, publication)
    keeper = runpy.run_path(str(staged / "keeper.py"))
    keeper["verify_keeper"](manifest)
    keeper["preflight"]()
    overlay = keeper["qualify_overlay"](proof, REQUEST, BINDING_SHA)
    alias = keeper["alias_proof"](json.loads(read(ALIAS, ALIAS_SHA)), REQUEST)
    keeper["actual_alias_result"]()
    base = keeper["base_modules"]()
    lock_path = RESULTS / ".training80-dcu-standby.lock"
    with os.fdopen(os.open(lock_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), "rb") as lock:
        st, named = os.fstat(lock.fileno()), lock_path.lstat()
        need(stat.S_ISREG(st.st_mode) and st.st_uid == UID and (st.st_dev, st.st_ino) == (named.st_dev, named.st_ino),
             "EXACT_CLUSTER_ADMISSION_LOCK")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(not any(os.path.lexists(path) for path in (root, authority, audit)), "EXACT_UNUSED_CP5_PRODUCTION_OWNER")
        clock = base.contract.Clock(time.time())
        keeper["cp4_history"](clock)
        keeper["require_qualification_accounting"](clock, overlay)
        need(keeper["accounting"](clock, [alias[0]]) == [alias], "EXACT_ORIGINAL_ALIAS_ACCOUNTING")
        control, queue = guard["current"]()
        holder, = guard["accounting"](step)
        need(holder == claim["current_holder_accounting"][:4] + holder[4:5] + claim["current_holder_accounting"][5:]
             and holder[2:4] == ["RUNNING", "0:0"] and
             guard["exclusive_interruptible_holder"](control, queue, step, expected_label),
             "EXACT_LIVE_REPLACEABLE_STANDBY")
        need(keeper["utc"](overlay[8]) <= time.time(), "EXACT_OVERLAY_BEFORE_RELEASE")
        audit.mkdir(mode=0o700)
        write(audit / "claim.json", raw_claim)
        cards = []
        for index, item in enumerate(worker["pci"]):
            sample = json.loads(read(folder / f"card-{index}.json"))
            need(sample["pci"] == item and sample["active"] is sample["synthetic"] is True and
                 sample["calls"] > 0 and -1 <= time.time() - sample["epoch"] <= 25, "EXACT_CURRENT_CARD_WITNESS")
            cards.append(dict(pci=item, calls=sample["calls"], epoch=sample["epoch"]))
        live = write(audit / "holder-witness.json", wire(dict(scope=REQUEST, row=holder, cards=cards)))
        terminal = guard["release"](claim, audit, expected_label, folder, worker)
        term_result = read(audit / "term-result.json")
        need(json.loads(term_result)["returncode"] == 0, "AUTHENTIC_OWNED_TERM_RETURN")
        pins = {name: claim["holder_pins"][name] for name in SOURCE_MODULES}
        pins["terminal"] = pin(read(folder / "terminal.json"))
        release = dict(request=REQUEST, parent=PARENT, node=NODE, kind="OBSERVED_OWNED_SYNTHETIC_RELEASE",
                       independent_observer=True, standby_request=claim["standby_request"], holder_row=terminal,
                       original_standby_SHA256=pins,
                       signal=dict(authenticated_observer=True, exclusive_once=True,
                                   epoch=(audit / "term-intent.json").stat().st_mtime, step=step,
                                   worker_PID=worker["worker_pid"], worker_SHA256=pins["worker"],
                                   signal="TERM", returncode=0, outcome_SHA256=pin(term_result), live_witness_SHA256=live))
        verified = keeper["holder_after_overlay"](release, REQUEST, base.slurm_accounting.is_terminal, overlay, time.time())
        need(verified == (terminal, pci), "INDEPENDENT_STANDBY_HANDOFF")
        keeper["census"](base.contract.Clock(time.time()), base, REQUEST, terminal)
        release_file = audit / "release.json"
        release_sha = write(release_file, wire(release))
        grant_file = audit / "grant.json"
        now = time.time()
        grant = dict(request=REQUEST, parent=PARENT, node=NODE, label=keeper["label"](REQUEST), port=claim["port"],
                     source_publication=publication, root_GO=True, ordinary_excluded=True, single_gpu_attempt=True,
                     issued_epoch=now, valid_until=now + keeper["WHOLE"] + 95, holder_release_SHA256=release_sha,
                     keeper_manifest_SHA256=manifest, cp5_resume_GO=True, resume5_inputs_SHA256=BINDING_SHA,
                     overlay_preflight_SHA256=OVERLAY_SHA, accelerate_skip_SHA256=proof["worker"]["accelerate_skip_SHA256"],
                     authority_alias_proof_SHA256=ALIAS_SHA, input_binding_SHA256=keeper["INPUT_SHA"],
                     compute_manifest_SHA256=keeper["COMPUTE_SHA"], preflight_result_SHA256=keeper["PREFLIGHT_SHA"],
                     independent_preflight_SHA256=keeper["INDEPENDENT_PREFLIGHT_SHA"],
                     original_CP4_inventory_SHA256=keeper["ORIGINAL_CP4_INVENTORY"],
                     original_CP4_terminal_SHA256=keeper["ORIGINAL_CP4_TERMINAL"])
        keeper["grant_gate"](grant, release_sha, manifest, time.time())
        grant_sha = write(grant_file, wire(grant))
        argv = [HOST, "-I", "-S", "-B", str(staged / "keeper.py"), "run", "--manifest-sha", manifest,
                "--binding", str(binding), "--binding-sha", BINDING_SHA, "--grant", str(grant_file),
                "--grant-sha", grant_sha, "--release", str(release_file), "--release-sha", release_sha,
                "--alias-proof", str(ALIAS), "--overlay-proof", str(preview)]
        write(audit / "owner-intent.json", wire(dict(scope=REQUEST, transport=transport,
                                                    manifest=manifest, argv_SHA256=pin(wire(argv)))))
    with (audit / "keeper.stdout").open("xb") as out, (audit / "keeper.stderr").open("xb") as err:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=err, cwd="/",
                                 start_new_session=True)
    pstat = Path(f"/proc/{child.pid}/stat")
    ticks = int(pstat.read_text().rsplit(") ", 1)[1].split()[19]) if pstat.is_file() else None
    result = dict(scope=REQUEST, owner_spawned=True, pid=child.pid, startticks=ticks, manifest=manifest,
                  closed_standby=terminal, release_SHA256=release_sha)
    write(audit / "owner-spawn.json", wire(result))
    return result


def main():
    packet = json.load(sys.stdin)
    transport = packet["request"]
    try:
        result = run(packet, transport)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        reason = str(exc)
        audit = RESULTS / ("training-gemma-vizwiz-cp5-launch-" + REQUEST)
        result = dict(error=type(exc).__name__, reason=reason if re.fullmatch("[A-Z_]+", reason) else None,
                      error_SHA256=pin(reason.encode()), signal_intent=(audit / "term-intent.json").is_file(),
                      owner_intent=(audit / "owner-intent.json").is_file(), no_replay=True)
    print(json.dumps(dict(request=transport, result=result), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
