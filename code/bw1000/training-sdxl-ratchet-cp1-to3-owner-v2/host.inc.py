ORIGINAL = RESULTS / "sdxl-ratchet-first-native-a0b179fcd5464490b783f9d55b005be1/durable/once/native"
DATA = RESULTS / "sdxl-cc0-ratchet-native-imagefolder-5a239b8df9b0458e81ce85ab2245b84a/imagefolder"
ORIGINAL_REHASH = "8595c08b9ddbb7e3cec08c38607e10db8f10176305046b5573a639aa4872bed3"
FILES = {"ORIGINAL-5777.json", "device.py", "host.py", "original_delta.py", "ratchet_input.py",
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
    cp = ORIGINAL / "checkpoint-1"
    need(cp.resolve(strict=True) == cp and {p.name for p in cp.iterdir()} == set(binding["files"]),
         "EXACT_ORIGINAL_CP1_DIRECTORY")
    for name, item in binding["files"].items():
        need(len(base.read(cp / name, item["SHA256"], 64 << 20)) == item["bytes"], "EXACT_ORIGINAL_CP1_EXTENT")


def stage(args):
    target, _ = paths(args.request)
    base = isolated(args.common, "qualified_single_card_stage", COMMON)
    support = {name: base.read(args.support / name, pin) for name, pin in base.SUPPORT.items()}
    manifest, members = source_files(base, HERE, args.manifest_sha)
    assets(base, json.loads(members["ORIGINAL-5777.json"]))
    target.mkdir(mode=0o700)
    (target / "support").mkdir(mode=0o700)
    for name, data in support.items():
        base.put(target / "support" / name, data)
    for name, data in {**members, "common.py": base.read(args.common, COMMON),
                       "SOURCE_FILES.json": manifest}.items():
        base.put(target / name, data)
    spec = dict(request=args.request, parent=PARENT, node=NODE, manifest_SHA256=args.manifest_sha, GPU_GO=False,
                original_rehash_SHA256=ORIGINAL_REHASH, pipeline_SHA256=PIPE_MANIFEST,
                planned_updates=2, nominal_steps=25)
    return dict(spec, stage_SHA256=base.put(target / "stage.json", base.wire(spec)))


def staged(base, target, request, digest=None):
    spec = json.loads(base.read(target / "stage.json", digest))
    need(spec["request"] == request and spec["parent"] == PARENT and spec["node"] == NODE
         and spec["GPU_GO"] is False and spec["original_rehash_SHA256"] == ORIGINAL_REHASH
         and spec["pipeline_SHA256"] == PIPE_MANIFEST and spec["planned_updates"] == 2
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
            (ORIGINAL, "/original-state", "ro"), (scratch, "/tmp", "rw"),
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
         and value["actual_GPU_initialization"] is False and value["CP1_members"] == 4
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
    result = dict(request=request, parent=PARENT, node=NODE, planned_updates=2, accounting=roles,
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
    need(science["request"] == request and science["planned_updates"] == 2, "EXACT_NATIVE_RESULT_SCOPE")
    result.update(scientific_result_SHA256=sha256(raw).hexdigest(), state=science["state"])
    if science["state"] != "NATIVE_RATCHET_CP3_PASS":
        result["optimizer_update_witnesses"] = science.get("witnessed_optimizer_updates")
        return result
    device = json.loads(base.read(work / "durable/device.json"))
    need(gpu is not None and device["request"] == request and device["step"] == gpu[0]
         and device["boot"] == auth["boot"] and device["pci"] in auth["pci"]
         and device["visible_devices"] == 1 and device["ordinal"] == 0, "EXACT_ONE_CARD_RESULT_BINDING")
    reader = isolated(paths(request)[0] / "reader.py", "ratchet_independent_reader",
                      json.loads(base.read(paths(request)[0] / "SOURCE_FILES.json"))["reader.py"]["SHA256"])
    reader.review(out, result["scientific_result_SHA256"], request, tensors=False)
    result.update(actual_PCI=device["pci"], checkpoint_wire_verified=True, actual_optimizer_updates=2)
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
