"""Hand off only the verified n17 standby to the frozen HY Motion owner."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
STAGE = ROOT / "incoming/hymotion-b10-cp1to2-v2-n17-a450b3ac112042bcb59561f8aeb2dd92-source"
MANIFEST = "09eff4af0250417ce228ed5e68e7e835995f984f0aa0064d90d9600dcf3eafd3"
OWNER_SHA = "ab3a3e487d0a7d5e1658d0a57be748e6c9b4ab94896236265036d8cc3d93ec6d"
SNAPSHOT_SHA = "98b45c22130c1e39a14ebb7393d85f2a763ffc2417de35a4f57fa303f3f05b8a"
CPU_RESULT = "88ab63875976a3dd67105fd56dcd5656709001092b0c1884b7fa5db4ecb94894"
CPU_ACCOUNTING = "960d7ff29d76477e187e89b20e5a0416ed0f0acd8f38c5de6b1209efdea7e04b"
PARENT, NODE = "1103606", "f13r1n17"
STANDBY, STEP = "5b002bafcb2c47b89cdd07d439705017", "1103606.6300"
PORT = 44017
HOST = "/usr/local/python3.12/bin/python3"
GUARD = "af9ecf3353272334289024dc615a63802181531fcb70086f92a78f4ba6d7907c"
PROBE = """
import hashlib, json, os, runpy, socket, sys
from pathlib import Path
path, pin, port, request = sys.argv[1:]
step = os.environ["SLURM_STEP_ID"]
assert os.environ["SLURM_JOB_ID"] == "1103606" and step.isdecimal()
assert os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
assert os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0", "(null)")
assert any("/job_1103606/step_" + step + "/" in row + "/" for row in
           Path("/proc/self/cgroup").read_text().splitlines())
assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == pin
observe = runpy.run_path(path)["snapshot"]
observe.__globals__["NODE"] = "f13r1n17"
snapshot = observe(False)
with socket.socket() as probe:
    probe.bind(("127.0.0.1", int(port)))
print(json.dumps(dict(snapshot, request=request, port=int(port), port_clear=True)))
"""


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def guard_namespace(source):
    require(digest(source) == GUARD, "EXACT_QUALIFIED_HANDOFF_GUARD")
    text = source.decode().split("def confirm_existing_release(", 1)[0]
    text = text.replace('PARENT, NODE = "1194900", "f13r3n03"', f'PARENT, NODE = {PARENT!r}, {NODE!r}')
    text = text.replace(
        'query("sacct", "-n", "-P", "-j", handle, "--format=" + FIELDS)',
        'query("sacct", "-n", "-P", "-j", handle, "-S", "2026-11-30T00:00:00", "--format=" + FIELDS)')
    scope = {"__name__": "verified_standby_guard"}
    exec(compile(text, "verified_standby_guard", "exec"), scope)
    require((scope["PARENT"], scope["NODE"]) == (PARENT, NODE), "EXACT_GUARD_PLACEMENT")
    return scope


def physical_probe(request, pci, guard, after_release=False):
    label = ("hymotion-n17-noderecheck-" if after_release else "hymotion-n17-release-") + request[:12]
    command = ["srun", "--exact", "--threads=1", "--immediate=5", "--jobid=" + PARENT,
               "-N1", "-n1", "--nodelist=" + NODE, "--cpus-per-task=2", "--mem=4096M",
               "--time=00:01:00", "--gres=none", "--job-name=" + label, "--chdir=/",
               HOST, "-I", "-S", "-B", "-c", PROBE, str(STAGE / "snapshot.py"),
               SNAPSHOT_SHA, str(PORT), request]
    result = subprocess.run(command, capture_output=True, timeout=48)
    require(result.returncode == 0, "EXACT_INDEPENDENT_PHYSICAL_PROBE_RC")
    row = json.loads(result.stdout)
    require(row["request"] == request and row["node"] == NODE and row["pci"] == pci
            and row["mode"] == "host_complete" and row["full_fd_inventory_performed"] is True
            and row["kfd_holder_count"] == 0 and row["port_clear"] is True and row["port"] == PORT
            and re.fullmatch(r"[a-f0-9-]{36}", row["boot_id"]), "VERIFIED_EMPTY_EIGHT_PCI")
    for delay in (0, 0.3, 0.6, 1, 2, 4):
        time.sleep(delay)
        matches = guard["accounting"](row["step"])
        if len(matches) == 1 and matches[0][1:4] == [label, "COMPLETED", "0:0"]:
            require(matches[0][5] == NODE and "gres" not in matches[0][6], "ZERO_GRES_ACCOUNTING")
            return dict(row, accounting=matches[0])
    raise ValueError("ORIGINAL_PHYSICAL_PROBE_TERMINAL_NOT_VISIBLE")


def reconcile_release(audit, request, tag, guard, note):
    prior = json.loads(guard["read"](audit / "intent.json", note["earlier_intent_SHA256"]))
    saved = json.loads(guard["read"](audit / "original-standby-terminal.json", note["holder_terminal_SHA256"]))
    failure = json.loads(guard["read"](audit / ("response-" + note["release_transport"] + ".json"),
                                         note["failed_response_file_SHA256"]))
    require(prior["request"] == failure["scope"] == request and prior["step"] == STEP
            and failure["detail"] == "EXACT_INDEPENDENT_PHYSICAL_PROBE_RC"
            and all(not (audit / name).exists() for name in
                    ("fresh-physical.json", "grant.json", "owner-intent.json", "owner-spawn.json")),
            "EXACT_RELEASE_WITH_FAILED_ZERO_GRES_AND_NO_AUTHORITY")
    [holder] = guard["accounting"](STEP)
    [probe] = guard["accounting"](note["failed_probe_step"])
    require(holder == saved["accounting"] and holder[:4] == [STEP, tag, "COMPLETED", "0:0"]
            and saved["worker_terminal"]["state"] == "WORKER_RETURNED"
            and probe[1:4] == ["hymotion-n17-release-" + request[:12], "FAILED", "1:0"]
            and probe[5] == NODE and "gres" not in probe[6]
            and guard["current"]() == ({}, {}), "EXACT_ALREADY_RELEASED_CURRENT_N17")
    return holder


def handoff(claim, publication, guard, note=None):
    os.umask(0o077)
    os.environ.update(TZ="UTC", LC_ALL="C")
    request = claim["request"]
    require(os.getuid() == 154459 and re.fullmatch(r"[a-f0-9]{32}", request)
            and re.fullmatch(r"[a-f0-9]{40}", publication) and claim["owner_GO"] is True
            and (claim["parent"], claim["node"], claim["standby_request"], claim["standby_step"],
                 claim["port"], claim["owner_manifest_SHA256"]) == (PARENT, NODE, STANDBY, STEP, PORT, MANIFEST),
            "PUBLISHED_EXACT_ONE_DCU_HANDOFF")
    guard["read"](STAGE / "SOURCE_FILES.json", MANIFEST)
    guard["read"](STAGE / "owner.py", OWNER_SHA)
    guard["read"](STAGE / "snapshot.py", SNAPSHOT_SHA)
    outcome = ROOT / "results" / ("hymotion-b10-cp1to2-v2-n17-" + request)
    require(not os.path.lexists(outcome), "ORIGINAL_HY_MOTION_SCOPE_ALREADY_PRESENT")
    audit = ROOT / "results" / ("hymotion-b10-n17-handoff-" + request)
    tag, folder, worker, pci = guard["verify_holder"](claim)
    save = guard["save"]
    released = note is not None and note.get("holder_terminal_SHA256") is not None
    if note is None:
        audit.mkdir(mode=0o700)
        save(audit / "intent.json", dict(request=request, publication=publication, step=STEP, node=NODE))
    elif released:
        holder = reconcile_release(audit, request, tag, guard, note)
        save(audit / "probe-correction-intent.json", dict(request=request, publication=publication,
             previous_probe=note["failed_probe_step"], original_release_SHA256=note["holder_terminal_SHA256"]))
    else:
        prior = json.loads(guard["read"](audit / "intent.json", note["earlier_intent_SHA256"]))
        require(prior["request"] == request and prior["step"] == STEP and prior["node"] == NODE
                and {file.name for file in audit.iterdir()} == {"intent.json"},
                "EXACT_ORIGINAL_INTENT_WITH_NO_SIGNAL_OR_LAUNCH")
        save(audit / "continuation-intent.json", dict(request=request, publication=publication,
             previous_intent_SHA256=note["earlier_intent_SHA256"]))
    if not released:
        holder = guard["release"](claim, audit, tag, folder, worker)
    proof = physical_probe(request, pci, guard, after_release=released)
    proof_sha = save(audit / "fresh-physical.json", proof)
    require(guard["current"]() == ({}, {}), "NODE_CHANGED_BEFORE_HY_MOTION_AUTHORITY")
    release_path = audit / "release.json"
    release_sha = save(release_path, dict(request=request, parent=PARENT, node=NODE,
                       holder=holder, boot=proof["boot_id"], pci=pci, source_SHA256=proof_sha,
                       worker_returned=True, independent_physical_clean=True))
    grant_path = audit / "grant.json"
    now = time.time()
    grant_sha = save(grant_path, dict(request=request, parent=PARENT, node=NODE, root_GO=True,
                     ordinary_excluded=True, single_gpu_attempt=True, release_SHA256=release_sha,
                     owner_manifest_SHA256=MANIFEST, qualified_CPU_result_SHA256=CPU_RESULT,
                     qualified_CPU_accounting_SHA256=CPU_ACCOUNTING, source_publication=publication,
                     port=PORT, issued_epoch=now, valid_until=now + 770))
    command = [HOST, "-I", "-S", "-B", str(STAGE / "owner.py"), "start",
               "--manifest-sha", MANIFEST, "--request", request, "--grant", str(grant_path),
               "--grant-sha", grant_sha, "--release", str(release_path), "--release-sha", release_sha]
    save(audit / "owner-intent.json", dict(request=request, grant_SHA256=grant_sha, release_SHA256=release_sha))
    with (audit / "owner.stdout").open("xb") as out, (audit / "owner.stderr").open("xb") as err:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True)
    ticks = (Path("/proc") / str(child.pid) / "stat").read_text().rsplit(") ", 1)[1].split()[19]
    receipt = dict(request=request, holder=holder, physical_accounting=proof["accounting"],
                   owner_PID=child.pid, owner_startticks=ticks, owner_spawned=True)
    save(audit / "owner-spawn.json", receipt)
    return receipt


if __name__ == "__main__":
    from base64 import b64decode

    packet = json.load(sys.stdin)
    sealed = b64decode(packet["claim"], validate=True)
    require(digest(sealed) == CLAIM_SHA256, "EXACT_PUBLISHED_HANDOFF_CLAIM")
    claim = json.loads(sealed)
    note = None
    if "continuation" in packet:
        authorization = b64decode(packet["continuation"], validate=True)
        require(digest(authorization) == CONTINUATION_SHA256, "EXACT_AUTHORIZED_CONTINUATION")
        note = json.loads(authorization)
        require(note["transport_request"] == REQUEST and note["scope"] == claim["request"]
                and note["original_claim_SHA256"] == CLAIM_SHA256, "EXACT_CONTINUATION_ORIGINAL_SCOPE")
    guard = guard_namespace(b64decode(packet["guard"], validate=True))
    try:
        value = handoff(claim, PUBLICATION, guard, note)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        value = dict(error_type=type(exc).__name__, detail=str(exc)[:160])
    value.pop("request", None)
    reply = dict(value, scope=claim["request"], request=REQUEST)
    audit = ROOT / "results" / ("hymotion-b10-n17-handoff-" + claim["request"])
    if audit.is_dir():
        guard["save"](audit / ("response-" + REQUEST + ".json"), reply)
    print(json.dumps(reply, sort_keys=True), flush=True)
