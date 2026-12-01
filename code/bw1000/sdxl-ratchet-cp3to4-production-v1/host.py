"""One guarded SDXL ratchet CP3 to CP4 update with independent zero-GRES readback."""

import argparse
import sys
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import tempfile
import time
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
RESULTS = ROOT / "results"
HERE = Path(__file__).resolve().parent
PARENT, NODE, UID = "1194900", "f13r3n03", 154459
STEP = re.compile(PARENT + r"\.\d+")
HASH = re.compile(r"[a-f0-9]{64}")
HOST_PYTHON = "/usr/local/python3.12/bin/python3"
APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
PIPE = RESULTS / "sdxl-official-pipeline18-verify-77973a00e2004b8cb79c38cce05b6eb9"
INPUT = RESULTS / "sdxl-cc0-first-update-imagefolder-525bd0bfd1e14123a8ebc50989d65447/input"
STOCK = ROOT / "incoming/SDXL-style18-apache-new-candidate-b3e855-v1/examples/text_to_image/train_text_to_image_lora_sdxl.py"
FRAME = RESULTS / "training-framework-bd24ec3-v1/framework/generation/src"
RUNTIME = RESULTS / "training-t06-sdxl-runtime-v1"
RUNTIME_PROBE = "01e28b94562367bff3fbb3fce25e563addb92df95b1592e45939e986f1f8d32e"
RUNTIME_STEP = "1194900.2666"
TRACKER_PROBE = "5b140c07143d8bf0adfaa97056f8a9b5d52f3e5214c6026b0db6d8d3981c1a7e"
TRACKER_STEP = "1194900.2667"
RUNTIME_TERMINAL = "bcf5d0fcbc9dc20682a0f63bd796ff865df7502feafe32e8c326b811d43617bb"
RUNTIME_ACCOUNTING_COLUMNS = "JobIDRaw,State,ExitCode,ElapsedRaw,Start,End,NodeList,AllocCPUS,AllocTRES"
RUNTIME_IMPORT_PINS = {
    "diffusers": ("0.39.0", "27b79203d8e25aa693aefceed1a03838b51cfe6359317e16cb50e941a79e2ac9"),
    "transformers": ("5.12.1", "135ddabaeed9a78e2a40f5fd5ec948361b59650c96ce9222cba011826ee17632"),
}
PIPE_MANIFEST = "b0a2515ad9a6422d83991788f6af7749bc50812ad0b4e028e52b86350c519175"
PIPE_COMPUTE = "94889d4de4fa1cc1b2b0b29dd7a626ecf3dc9d1e9295cbe6e5db6efd1111806d"
PIPE_TERMINAL = "7f9b347ff57184c1d0529f23f7c566b0a04c8596d0c1cfd81dcfdf8d9c331ccd"
RUN = "15145c880bd9d3ce08c09607b8ed43a93fae7ddb9f3c73459a81e7c42bcf4c63"
WITNESS = "6305e21a7a85a11b6706b5fe17e7d9a6a852a68a49b7a5f4c8cf804706856568"
STOCK_PIN = "b3e85543eaeeb42edd67dca0ffbc54391e4d8fa33b44aa1522e24b31ffc6c7bd"
FRAME_PIN = "1965014be6e0040ffb6ba033f491569c5530a8a8d665012b46247a5ff43ed5e7"
COMMON = "2e930484905b4fc0f66ece94ab97f6a41cc9d29d623ea9ed8479b801ad02f6d2"
PILOT = "597fc5f98d31de70777f4df665c50f6ef19537be86b664d42d66872804e25fc6"
LEGACY = "ae52680a5916e28765f82fff72ac8cdd6374f667bf0849dcc00108854c6d34b0"
INPUT_PINS = {
    "painted_stool.png": "ebc9641bdc1c3b1db45821abb81585fa92ee65da97bbcef04bf227f47b82cd73",
    "painted_stool.txt": "c27d943853f15401eafa9efc17bda3b8c32e19da316e45496afd4fb30d30435b",
    "tool_chest.png": "df0806d6195e8b78ac45b5833356ae7ca656e6ce3bd2cce85434082d81cbf274",
    "tool_chest.txt": "0a2f6b50e1631cb5a5dc5ac47c6c34e694275288f6176f2a01b0bdcea41a4506",
}


def need(condition, code):
    if not condition:
        raise ValueError(code)


def label(request):
    need(re.fullmatch(r"[a-f0-9]{32}", request) and request[:12] not in {"c5eda9cfa6ad", "fd93b793bbbd"},
         "NEW_REQUEST_ID")
    need(request[:12] not in {"a0b179fcd546", "1bef2b14ca9e"}, "NO_HISTORICAL_REQUEST")
    need(request == cp4.REQUEST, "EXACT_NEW_CP4_OPT_IN_REQUEST")
    return "sdxl-ratchet-cp3to4-v1-" + request[:12]


def paths(request):
    return ROOT / "incoming" / (label(request) + "-stage"), RESULTS / label(request)


def isolated(path, name, digest):
    raw = path.read_bytes()
    need(len(raw) <= 128 << 10 and sha256(raw).hexdigest() == digest and path.resolve(strict=True) == path,
         "PINNED_OPERATOR_DEPENDENCY")
    spec = spec_from_file_location(name, path)
    result = module_from_spec(spec)
    exec(compile(raw, str(path), "exec"), result.__dict__)
    return result


cp4 = isolated(HERE / "cp4_contract.py", "cp4_contract", '2275207f252f9ef93b407a8bfb50012ae700ff83d800ea8e571738e4eac51547')
sys.modules["cp4_contract"] = cp4


def common(target):
    base = isolated(target / "common.py", "qualified_single_card_common", COMMON)
    base.ROOT, base.RESULTS, base.PARENT, base.NODE, base.UID, base.STEP = ROOT, RESULTS, PARENT, NODE, UID, STEP
    base.label, base.step_spec = label, step_spec
    old, snap, account, owned = base.binder(target)
    old.ROOT, old.PARENT, old.NODE, old.UID, old.STEP = ROOT, PARENT, NODE, UID, STEP
    raw_account = old.account

    def scoped_account(job=PARENT, since=None):
        return raw_account(job=job, since=since)

    old.account = scoped_account
    snap.NODE, snap.STEP = NODE, STEP
    return base, old, snap, account, owned


ORIGINAL = RESULTS / "sdxl-ratchet-cp1to3-v3-f3c01f22ebec/durable/once"
SAMPLER = RESULTS / "sdxl-ratchet-cp4-prebind-ecffc5fc811d423097a794a0ed4e27a0/work/continuity-once"
DATA = RESULTS / "sdxl-cc0-ratchet-native-imagefolder-5a239b8df9b0458e81ce85ab2245b84a/imagefolder"
ORIGINAL_REHASH = '9cbc3b260a28a0d487e340c4bcc760f5b13aaba73b5665a41e38fc04d14f1784'
FILES = {"cp4_contract.py", "device.py", "host.py", "original_delta.py", "ratchet_input.py",
         "reader.py", "resume_contract.py", "run.py", "sdxl_cc0_witness.py", "transforms.py"}


def source_files(base, directory, digest):
    raw = base.read(directory / "SOURCE_FILES.json", digest)
    pins = json.loads(raw)
    need(set(pins) == FILES, "EXACT_RENDERED_SOURCE_MEMBERS")
    values = {name: base.read(directory / name, pin["SHA256"]) for name, pin in pins.items()}
    need(all(len(values[name]) == pins[name]["bytes"] for name in FILES), "EXACT_RENDERED_SOURCE_EXTENTS")
    return raw, values


def assets(base, binding):
    pipeline = json.loads(base.read(PIPE / "source/pipeline.json", PIPE_MANIFEST))
    proof = json.loads(base.read(PIPE / "compute.json", PIPE_COMPUTE))
    terminal = json.loads(base.read(PIPE / "terminal.json", PIPE_TERMINAL))
    need(len(pipeline) == proof["exact_readonly_pipeline_files"] == 18
         and sum(pin["bytes"] for pin in pipeline.values()) == proof["full_verified_bytes"] == 13878864542
         and proof["step"] == terminal["accounting"][0][0] == "1103606.5007"
         and terminal["accounting"][0][2:4] == ["COMPLETED", "0:0"] and terminal["passed"] is True
         and proof["full_manifest_SHA256"] == PIPE_MANIFEST and proof["actual_optimizer_updates"] == 0,
         "EXACT_ORIGINAL_5007_ADMISSION")
    base.read(STOCK, STOCK_PIN)
    base.read(FRAME / "gencuda/backends/sdxl_training.py", FRAME_PIN)
    need(DATA.resolve(strict=True) == DATA and {p.name for p in DATA.iterdir()} ==
         {"metadata.jsonl", "view-00-rgb.png", "view-01-rgb.png", "view-02-rgb.png"}, "EXACT_RATCHET_VIEW_NAMES")
    base.read(DATA / "metadata.jsonl", "d7373fbc49de2e5f6c03794c875b0078c28c6dd823e9350083146056a4c7afc0")
    for name, pin in RUNTIME_IMPORT_PINS.items():
        base.read(RUNTIME / "site" / name / "__init__.py", pin[1], 2 << 20)
    base.read(ORIGINAL / "result.json", cp4.CP3_RESULT, 64 << 10)
    for name, digest in cp4.EVIDENCE_FILES.items():
        raw = base.read(SAMPLER / name, digest, 64 << 10)
        need(name != "sampler-state.private.bin" or len(raw) == 5056, "EXACT_3755_STATE_EXTENT")
    cp = ORIGINAL / "native/checkpoint-3"
    need(cp.resolve(strict=True) == cp and {p.name for p in cp.iterdir()} == set(binding["files"]),
         "EXACT_ORIGINAL_CP1_DIRECTORY")
    for name, item in binding["files"].items():
        need(len(base.read(cp / name, item["SHA256"], 64 << 20)) == item["bytes"], "EXACT_ORIGINAL_CP1_EXTENT")


def stage(args):
    target, _ = paths(args.request)
    base = isolated(args.common, "qualified_single_card_stage", COMMON)
    support = {name: base.read(args.support / name, pin) for name, pin in base.SUPPORT.items()}
    manifest, members = source_files(base, HERE, args.manifest_sha)
    assets(base, {"files": {name: dict(bytes=size, SHA256=pin)
                             for name, (size, pin) in cp4.CP3_FILES.items()}})
    target.mkdir(mode=0o700)
    (target / "support").mkdir(mode=0o700)
    for name, data in support.items():
        base.put(target / "support" / name, data)
    for name, data in {**members, "common.py": base.read(args.common, COMMON),
                       "SOURCE_FILES.json": manifest}.items():
        base.put(target / name, data)
    spec = dict(request=args.request, parent=PARENT, node=NODE, manifest_SHA256=args.manifest_sha, GPU_GO=False,
                original_rehash_SHA256=ORIGINAL_REHASH, pipeline_SHA256=PIPE_MANIFEST,
                planned_updates=1, nominal_steps=25)
    return dict(spec, stage_SHA256=base.put(target / "stage.json", base.wire(spec)))


def staged(base, target, request, digest=None):
    spec = json.loads(base.read(target / "stage.json", digest))
    need(spec["request"] == request and spec["parent"] == PARENT and spec["node"] == NODE
         and spec["GPU_GO"] is False and spec["original_rehash_SHA256"] == ORIGINAL_REHASH
         and spec["pipeline_SHA256"] == PIPE_MANIFEST and spec["planned_updates"] == 1
         and spec["nominal_steps"] == 25, "EXACT_RATCHET_STAGE_SCOPE")
    source_files(base, target, spec["manifest_SHA256"])


def scheduler_guard(target, old, own=None):
    need(NODE != "f12r3n03", "OLD_188_NOT_RELEASED")
    owner, = map(old.fields, old.query(["scontrol", "show", "job", PARENT, "--oneliner"]))
    reserved, = old.query(["squeue", "-h", "-j", PARENT, "-o", "%i|%T|%N"])
    jid, state, nodelist = reserved.split("|")
    need(owner["JobId"] == jid == PARENT and owner["JobState"] == state == "RUNNING"
         and owner["UserId"].endswith(f"({UID})") and "gres/dcu=320" in owner["AllocTRES"].split(",")
         and old.on_node(owner["NodeList"]) and old.on_node(nodelist), "EXACT_PARENT_DUAL_OWNER")
    selected = {}
    for line in old.query(["scontrol", "show", "step", PARENT, "--oneliner"]):
        row = old.fields(line)
        step = row["StepId"]
        if step in (PARENT + ".extern", PARENT + ".batch"):
            continue
        need(STEP.fullmatch(step) and row.get("NodeList"), "EXACT_CONTROLLER_STEP_ROWS")
        if old.on_node(row["NodeList"]):
            need(row["NodeList"] == NODE and step not in selected, "EXACT_NODE_SINGLETON_ROWS")
            selected[step] = (row.get("Name", row.get("JobName")), row["State"], row.get("TRES", row.get("AllocTRES")))
    if own is not None:
        step, name = own
        row = selected.pop(step, None)
        need(row is not None and row[:2] == (name, "RUNNING") and old.tres(row[2], 1, 8, 64000),
             "EXACT_NEW_ONE_DCU_STEP")
    need(not selected, "OTHER_NUMBERED_CONTROLLER_STEP")
    queue_seen = set()
    for line in old.query(["squeue", "--steps", "-h", "-j", PARENT, "-o", "%i|%j|%N"]):
        step, name, nodes = line.split("|")
        if step not in (PARENT + ".extern", PARENT + ".batch"):
            need(STEP.fullmatch(step) and step not in queue_seen
                 and (not old.on_node(nodes) or own == (step, name) and nodes == NODE),
                 "OTHER_NUMBERED_QUEUE_STEP")
            queue_seen.add(step)
    for step, name, state, _, _, nodes, *_ in old.account():
        if STEP.fullmatch(step) and state not in {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT",
                                                 "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED"}:
            need(nodes and nodes != "None assigned" and
                 (not old.on_node(nodes) or own == (step, name) and nodes == NODE and state == "RUNNING"),
                 "UNATTESTED_NUMBERED_ACCOUNTING")


def container(target, scratch, mounts, argv, *, gpu):
    dirs = ((target, "/scope", "ro"), (PIPE / "source", "/pipeline-spec", "ro"),
            (STOCK, "/stock-trainer.py", "ro"), (FRAME, "/framework", "ro"),
            (DATA, "/ratchet-input", "ro"), (RUNTIME, "/training-runtime", "ro"),
            (ORIGINAL / "native", "/original-state", "ro"), (ORIGINAL / "result.json", "/cp3-result.json", "ro"),
            (SAMPLER, "/sampler-proof", "ro"), (scratch, "/tmp", "rw"),
            (Path("/usr/local/hyhal"), "/opt/hyhal", "ro"), *mounts)
    command = [APPTAINER, "exec", *(["--rocm"] if gpu else []), "--contain", "--no-mount", "home,cwd", "--pwd", "/"]
    for source, dest, mode in dirs:
        command += ["--bind", f"{source.as_posix()}:{dest}:{mode}"]
    shell = ("set -euo pipefail; ulimit -c 0; source /opt/dtk/env.sh >&2; "
             "unset PYTHONPYCACHEPREFIX MIOPEN_SYSTEM_DB_PATH MIOPEN_LOCKFILE_DIR MIOPEN_LOCKFILE_PATH "
             "XDG_CONFIG_HOME XDG_CACHE_HOME XDG_DATA_HOME; "
             "export PYTHONPATH=/training-runtime/site PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 "
             "MODELSCOPE_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
             "HOME=/tmp HF_HOME=/tmp/hf OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1; "
             + ("" if gpu else "export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1; ")
             + 'export SDXL_SINGLE_DCU_OWNER_REQUEST="$1"; shift; exec /usr/bin/python3 -B -u "$@"')
    return [*command, str(ROOT / "containers/dtk26-sandbox-r1"), "/bin/bash", "--noprofile", "--norc",
            "-c", shell, "sdxl-ratchet-owner", *argv]


def guest(target, work, scratch, request, pin):
    mounts = ((PIPE / "pipeline", "/official-sdxl", "ro"), (work / "owner", "/owner", "ro"),
              (work / "durable", "/durable", "rw"))
    return container(target, scratch, mounts, [
        request, "/scope/device.py", pin, "run", "--request", request, "--pipeline", "/official-sdxl",
        "--pipeline-manifest", "/pipeline-spec/pipeline.json", "--pipeline-manifest-sha", PIPE_MANIFEST,
        "--framework", "/framework", "--original-trainer", "/stock-trainer.py", "--input", "/ratchet-input",
        "--work", "/durable/once"], gpu=True)


def probe(target, work, request, step, base, role, mounts=(), tail=(), seconds=35):
    with tempfile.TemporaryDirectory(prefix="sdxl-ratchet-cpu-", dir="/tmp") as directory:
        command = container(target, Path(directory), mounts, [request, "/scope/reader.py", role, request, step, *tail],
                            gpu=False)
        with (work / (role + "-stderr.log")).open("xb") as error:
            child = subprocess.run(command, cwd="/", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=error, timeout=seconds, check=False)
        need(child.returncode == 0 and 0 < len(child.stdout) <= 32 << 10, "EXACT_ZERO_GRES_NATIVE_CPU_PROBE")
        result = json.loads(child.stdout)
        need(result["request"] == request and result["step"] == step and result["role"] == role
             and result["actual_GPU_initialization"] is False, "BOUND_CPU_PROBE_RESULT")
        return base.put(work / (role + ".json"), base.wire(result))


def preflight(target, work, request, step, base):
    probe(target, work, request, step, base, "pre-runtime")
    return 0


def pre_runtime(base, work, request, step):
    raw = base.read(work / "pre-runtime.json")
    value = json.loads(raw)
    need(value["request"] == request and value["step"] == step and value["role"] == "pre-runtime"
         and value["actual_GPU_initialization"] is False and value["CP3_members"] == 4
         and value["sampler_SHA256"] == cp4.EVIDENCE_FILES["sampler-state.private.bin"]
         and value["reference_role"] == cp4.ROLE
         and value["static_source_verified"] is True, "EXACT_SAME_STEP_CPU_RUNTIME_PREFLIGHT")
    return sha256(raw).hexdigest()


def independent_post(args, target, work, base, old, account, intent, gpu):
    with old.held_lock():
        scheduler_guard(target, old)
        need(base.role_row(old, args.request, "post") is None, "EXCLUSIVE_POST_LABEL")
        base.put(work / "post-intent.json", base.wire(dict(intent, gpu_step=gpu[0])))
        base.short(target, work, args.request, "post", args.auth_sha, old, account)


def observe(request, work, base, old):
    roles = {role: base.role_row(old, request, role) for role in ("pre", "gpu", "post")}
    cpu_row = old.matching(old.account(), name=label(request) + "-cpu-read")
    if cpu_row is not None:
        need(cpu_row[5] == NODE and old.tres(cpu_row[6], 0, 2, 16384), "EXACT_CPU_READER_ACCOUNTING_SCOPE")
    result = dict(request=request, parent=PARENT, node=NODE, planned_updates=1, accounting=roles,
                  CPU_read_accounting=cpu_row, independent_CPU_state_verified=False,
                  gpu_intent=(work / "gpu-intent.json").is_file(), cleanup_verified=False,
                  scientific_pass=False, actual_optimizer_updates=None, formal_domain_credit=0)
    if not (work / "auth.json").is_file():
        return result
    auth = scope(json.loads(base.read(work / "auth.json")), request)
    gpu = roles["gpu"]
    if all(roles.values()) and roles["post"][2:4] == ["COMPLETED", "0:0"]:
        pre, gpu, post = [base.role_row(old, request, role, terminal=True) for role in ("pre", "gpu", "post")]
        before, _ = base.proof(work, request, "pre", pre)
        after, _ = base.proof(work, request, "post", post)
        intended = json.loads(base.read(work / "post-intent.json"))
        need(before["boot_id"] == after["boot_id"] == auth["boot"] and before["pci"] == after["pci"] == auth["pci"]
             and after["owned_processes_remaining"] == 0 and pre[2:4] == ["COMPLETED", "0:0"]
             and intended["request"] == request and intended["gpu_step"] == gpu[0]
             and pre[8] <= gpu[7] <= gpu[8] <= post[7], "INDEPENDENT_PHYSICAL_CLEAN_POST")
        result.update(cleanup_verified=True, pre_runtime_SHA256=pre_runtime(base, work, request, pre[0]))
    out = work / "durable/once"
    if not (out / "result.json").is_file():
        return result
    raw = base.read(out / "result.json")
    science = json.loads(raw)
    need(science["request"] == request and science["planned_updates"] == 1, "EXACT_NATIVE_RESULT_SCOPE")
    result.update(scientific_result_SHA256=sha256(raw).hexdigest(), state=science["state"])
    if science["state"] != "NATIVE_RATCHET_CP4_PASS":
        result["optimizer_update_witnesses"] = science.get("witnessed_optimizer_updates")
        return result
    device = json.loads(base.read(work / "durable/device.json"))
    need(gpu is not None and device["request"] == request and device["step"] == gpu[0]
         and device["boot"] == auth["boot"] and device["pci"] in auth["pci"]
         and device["visible_devices"] == 1 and device["ordinal"] == 0, "EXACT_ONE_CARD_RESULT_BINDING")
    reader = isolated(paths(request)[0] / "reader.py", "ratchet_independent_reader",
                      json.loads(base.read(paths(request)[0] / "SOURCE_FILES.json"))["reader.py"]["SHA256"])
    reader.review(out, result["scientific_result_SHA256"], request, tensors=False)
    result.update(actual_PCI=device["pci"], checkpoint_wire_verified=True, actual_optimizer_updates=1)
    result["scientific_pass"] = result["cleanup_verified"] and gpu[2:4] == ["COMPLETED", "0:0"]
    cpu = work / "cpu-state.json"
    if cpu.is_file():
        cpu_raw = base.read(cpu)
        item = json.loads(cpu_raw)
        row = cpu_row
        result["independent_CPU_state_verified"] = (
            result["scientific_pass"] and item["request"] == request and item["role"] == "cpu-state"
            and item["scientific_result_SHA256"] == result["scientific_result_SHA256"]
            and item["actual_GPU_initialization"] is False and item["native_CPU_state_checked"] is True
            and row is not None and row[0] == item["step"] and row[2:4] == ["COMPLETED", "0:0"]
            and roles["post"][8] <= row[7] <= row[8])
        result["CPU_state_SHA256"] = sha256(cpu_raw).hexdigest()
    return result


def cpu_read(args, target, work, base, old):
    job, idx = os.environ.get("SLURM_JOB_ID", ""), os.environ.get("SLURM_STEP_ID", "")
    step = job + "." + idx
    receipt_path = work / "controller-outcome.json"
    receipt = json.loads(base.read(receipt_path, args.terminal_sha))
    staged(base, target, args.request)
    checked = observe(args.request, work, base, old)
    need(receipt["request"] == args.request and receipt["scientific_pass"] is checked["scientific_pass"] is True
         and receipt["scientific_result_SHA256"] == checked["scientific_result_SHA256"]
         and checked["cleanup_verified"] is True, "REQUIRE_SEALED_RUN_AND_INDEPENDENT_POST")
    row = old.matching(old.account(), step=step, name=label(args.request) + "-cpu-read")
    controller = [old.fields(line) for line in old.query(["scontrol", "show", "step", step, "--oneliner"])]
    live = [entry for entry in controller if entry.get("StepId") == step]
    need(job == PARENT and STEP.fullmatch(step) and os.geteuid() == UID and socket.gethostname().split(".")[0] == NODE
         and not os.environ.get("SLURM_STEP_GPUS")
         and len(os.sched_getaffinity(0)) >= 2 and len(live) == 1
         and live[0].get("State") == "RUNNING" and live[0].get("NodeList") == NODE
         and live[0].get("Name", live[0].get("JobName")) == label(args.request) + "-cpu-read"
         and old.tres(live[0].get("TRES", live[0].get("AllocTRES", "")), 0, 2, 16384)
         and row is not None and row[2] == "RUNNING" and row[5] == NODE and old.tres(row[6], 0, 2, 16384)
         and re.search(rf"/job_{job}(?:\.scope)?/step_{idx}(?:\.scope)?(?:/|$)",
                       Path("/proc/self/cgroup").read_text(), re.MULTILINE), "EXACT_INDEPENDENT_ZERO_GRES_CPU_SCOPE")
    base.put(work / "cpu-state-intent.json", base.wire(dict(request=args.request, step=step, terminal_SHA256=args.terminal_sha)))
    pin = probe(target, work, args.request, step, base, "cpu-state", ((work / "durable/once", "/readback", "ro"),),
                (checked["scientific_result_SHA256"],), seconds=100)
    print(json.dumps(dict(request=args.request, step=step, CPU_state_SHA256=pin), sort_keys=True))
    return 0


def scope(auth, request):
    need(set(auth) == {"request", "parent", "node", "stage_SHA256", "epoch", "deadline", "port", "boot", "pci",
         "root_GO", "ordinary_excluded", "fresh_physical_SHA256"} and auth["request"] == request
         and auth["parent"] == PARENT and auth["node"] == NODE and auth["root_GO"] is auth["ordinary_excluded"] is True
         and all(HASH.fullmatch(auth[key]) for key in ("stage_SHA256", "fresh_physical_SHA256"))
         and all(type(auth[key]) in (int, float) for key in ("epoch", "deadline"))
         and 300 < auth["deadline"] - auth["epoch"] <= 2250
         and type(auth["port"]) is int and 20000 <= auth["port"] <= 60999
         and re.fullmatch(r"[0-9a-f-]{36}", auth["boot"]) and len(auth["pci"]) == 8
         and sorted(set(auth["pci"])) == auth["pci"]
         and all(re.fullmatch(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", x) for x in auth["pci"]),
         "EXACT_FRESH_ROOT_AUTHORITY")
    return auth


def step_spec(target, work, request, role, auth_sha):
    cpu, mem, mins = (8, 64000, 30) if role == "gpu" else (2, 2048, 1)
    return ["srun", "--exact", "--threads=1", "--immediate=5", "--jobid=" + PARENT, "--nodes=1", "--ntasks=1",
            "--nodelist=" + NODE, "--cpus-per-task=" + str(cpu), "--mem=" + str(mem) + "M", "--time=" + str(mins),
            "--gres=" + ("dcu:1" if role == "gpu" else "none"), "--job-name=" + label(request) + "-" + role,
            HOST_PYTHON, "-I", "-S", "-B", str(target / "host.py"), "compute-" + role,
            "--request", request, "--auth-sha", auth_sha]


def compute(args, target, work, base, old, snap, owned):
    auth = scope(json.loads(base.read(work / "auth.json", args.auth_sha)), args.request)
    staged(base, target, args.request, auth["stage_SHA256"])
    role = args.mode.removeprefix("compute-")
    intent = json.loads(base.read(work / (role + "-intent.json")))
    need(intent["request"] == args.request and intent["auth_SHA256"] == args.auth_sha
         and auth["epoch"] <= time.time() < auth["deadline"], "EXACT_ROLE_INTENT")
    if role != "pre":
        auth["pre_SHA256"] = intent["pre_SHA256"]
    if role == "post":
        terminal = base.role_row(old, args.request, "gpu", terminal=True)
        need(terminal is not None and intent["gpu_step"] == terminal[0], "EXACT_GPU_TERMINAL_BEFORE_POST")
        auth["prior_gpu_step"] = terminal[0]
    step = base.physical(target, auth, role, work, old, snap, owned)
    if role == "pre":
        return preflight(target, work, args.request, step, base)
    if role == "post":
        return 0
    scratch = Path(tempfile.mkdtemp(prefix="sdxl-one-", dir="/tmp"))
    base.put(scratch / ".sdxl-owner-request", (args.request + "\n").encode())
    doc = dict(request=args.request, step=step, boot=auth["boot"], pci=auth["pci"], node=NODE, parent=PARENT)
    pin = base.put(work / "owner/DEVICE.json", base.wire(doc))
    owned.native_command = lambda argv, _: b"/scope/device.py" in argv and args.request.encode() in argv
    registry = {}
    child = rc = failure = cleanup = None
    def interrupt(signum, _):
        raise InterruptedError(signum)

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, interrupt)
    try:
        base.put(work / "gpu-worker-intent.json", base.wire(dict(doc, owner_SHA256=pin)))
        with (work / "native.log").open("xb") as out:
            child = subprocess.Popen(guest(target, work, scratch, args.request, pin), stdin=subprocess.DEVNULL,
                                     cwd="/", stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            pid = owned.snapshot().get(child.pid)
            if pid:
                registry[child.pid] = {key: pid[key] for key in ("PID", "PPID", "PGID", "startticks", "state")}
            deadline = min(auth["deadline"] - 30, time.time() + 1740)
            while rc is None:
                owned.refresh(registry, work)
                need(time.time() < deadline, "GPU_CHILD_DEADLINE")
                try:
                    rc = child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
    except BaseException as error:
        failure = type(error).__name__
    finally:
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(signum, signal.SIG_IGN)
        try:
            cleanup = owned.cleanup(registry, work, grace=6)
            if child is not None:
                child.wait(timeout=2)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            failure = failure or type(error).__name__
        base.put(work / "owned-final.json", base.wire(dict(request=args.request, step=step, registry=registry,
                 cleanup=cleanup, child_rc=rc, error=failure, scratch_retained=True)))
    return 0 if rc == 0 and failure is None and cleanup["owned_processes_remaining"] == 0 else 2


def start(args, target, work, base, old, account):
    raw = base.read(args.auth, args.auth_sha, 16 << 10)
    auth = scope(json.loads(raw), args.request)
    need(os.geteuid() == UID and auth["epoch"] <= time.time() < auth["epoch"] + 55, "FRESH_ROOT_AUTHORITY_WINDOW")
    staged(base, target, args.request, auth["stage_SHA256"])
    started = attempted = False
    seen = None
    phase = "shared_admission"
    try:
        with old.held_lock():
            scheduler_guard(target, old)
            need(all(base.role_row(old, args.request, role) is None for role in ("pre", "gpu", "post"))
                 and time.time() < auth["epoch"] + 55, "EXCLUSIVE_SLURM_LABELS")
            work.mkdir(mode=0o700)
            started = True
            for name in ("owner", "durable"):
                (work / name).mkdir(mode=0o700)
            base.put(work / "auth.json", raw)
            intent = dict(request=args.request, auth_SHA256=args.auth_sha)
            phase = "zero_gres_pre"
            base.put(work / "pre-intent.json", base.wire(intent))
            pre = base.short(target, work, args.request, "pre", args.auth_sha, old, account)
            _, pin = base.proof(work, args.request, "pre", pre)
            pre_runtime(base, work, args.request, pre[0])
            scheduler_guard(target, old)
            need(time.time() < auth["epoch"] + 105 and base.role_row(old, args.request, "gpu") is None,
                 "FRESH_ONE_DCU_ADMISSION")
            intent["pre_SHA256"] = pin
            base.put(work / "gpu-intent.json", base.wire(intent))
            attempted = True
            phase = "new_gpu_visibility"
            with (work / "gpu-srun.log").open("xb") as out:
                child = subprocess.Popen(step_spec(target, work, args.request, "gpu", args.auth_sha),
                                         cwd="/", stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
                until = time.monotonic() + 40
                while time.monotonic() < until and not (work / "gpu.json").is_file():
                    time.sleep(.25)
                if (work / "gpu.json").is_file():
                    observation = json.loads(base.read(work / "gpu.json"))
                    need(observation["request"] == args.request and observation["role"] == "gpu"
                         and STEP.fullmatch(observation["step"]), "UNIQUE_NUMBERED_GPU_OBSERVED")
                    seen = observation["step"]
                    if child.poll() is None:
                        scheduler_guard(target, old, (seen, label(args.request) + "-gpu"))
                else:
                    numbered = base.role_row(old, args.request, "gpu")
                    need(numbered is not None, "GPU_LAUNCH_UNKNOWN_NEVER_REPLAY")
                    seen = numbered[0]
        phase = "original_gpu_terminal"
        child.wait(timeout=max(1, auth["deadline"] - time.time()))
        gpu = base.wait_role(old, account, args.request, "gpu")
        need(gpu[0] == seen, "SAME_NUMBERED_GPU_TERMINAL")
        phase = "independent_zero_gres_post"
        independent_post(args, target, work, base, old, account, intent, gpu)
        phase = "terminal_readback"
        outcome = observe(args.request, work, base, old)
    except BaseException as error:
        followup = None
        if attempted and not (work / "post-intent.json").exists() and phase != "independent_zero_gres_post":
            try:
                gpu = base.role_row(old, args.request, "gpu", terminal=True)
                if gpu is not None and (seen is None or gpu[0] == seen):
                    independent_post(args, target, work, base, old, account, intent, gpu)
                    followup = observe(args.request, work, base, old)
            except Exception as post_error:
                followup = {"post_error_type": type(post_error).__name__,
                            "post_error_SHA256": sha256(str(post_error).encode()).hexdigest()}
        outcome = dict(request=args.request, planned_updates=1, actual_optimizer_updates=None, followup=followup, scientific_pass=False,
                       known_numbered_gpu=seen, failure=dict(phase=phase, type=type(error).__name__,
                                                            detail_SHA256=sha256(str(error).encode()).hexdigest()))
    result = dict(outcome, launch_claimed=started, gpu_launch_attempted=attempted, auto_replay=False)
    if started:
        base.put(work / "controller-outcome.json", base.wire(result))
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
    return 0 if result["scientific_pass"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("stage", "start", "terminal", "cpu-read", "compute-pre", "compute-gpu", "compute-post"):
        command = sub.add_parser(name)
        command.add_argument("--request", required=True)
        if name == "stage":
            for key in ("common", "support"):
                command.add_argument("--" + key, required=True, type=Path)
            command.add_argument("--manifest-sha", required=True)
        elif name == "cpu-read":
            command.add_argument("--terminal-sha", required=True)
        elif name != "terminal":
            command.add_argument("--auth-sha", required=True)
            if name == "start":
                command.add_argument("--auth", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(TZ="UTC", SLURM_TIME_FORMAT="standard", LC_ALL="C")
    target, work = paths(args.request)
    if args.mode == "stage":
        print(json.dumps(stage(args), sort_keys=True))
        return 0
    base, old, snap, account, owned = common(target)
    if args.mode == "start":
        return start(args, target, work, base, old, account)
    if args.mode == "terminal":
        staged(base, target, args.request)
        print(json.dumps(observe(args.request, work, base, old), sort_keys=True))
        return 0
    if args.mode == "cpu-read":
        return cpu_read(args, target, work, base, old)
    return compute(args, target, work, base, old, snap, owned)


if __name__ == "__main__":
    raise SystemExit(main())
