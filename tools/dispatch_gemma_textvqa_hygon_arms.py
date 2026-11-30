"""Dispatch the complete TextVQA workload for each admitted Hygon adapter."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import time
from uuid import uuid4


PROJECT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
ASSETS = PROJECT / "incoming/gemma-textvqa-val5000-hygon-native-assets-v1"
INPUTS = PROJECT / "incoming/gemma-textvqa-val5000-native-input-e03a9c3516e1-v1"
WORKER = PROJECT / "incoming/gemma-textvqa-val5000-hygon-native-worker-473b73b352cf-v1/run_gemma_textvqa_hygon_arm.py"
LEGACY = PROJECT / "incoming/training-gemma-usgs-confirmatory96-480d9f01d278-v2-source"
DOMAIN = PROJECT / "results/training-gemma-usgs72-fresh-initial-domain25-v1"
BASE = PROJECT / "results/training-gemma-original-model-v1"
PARENT = "1103606"
ARMS = {
    "Hygon": ("f13r1n14", "1103606.5947", "training80-dcu-standby-c5bf14001119-f13r1n14", "897b5aadef83c6c4cdab76d2a3d9a24c83e3eb47c6e97a48e7f71e8e24b3515c"),
    "Hygon_before": ("f13r1n19", "1103606.5956", "training80-dcu-standby-46059f174209-f13r1n19", "e6b624e3342df4d84751be5b65c2722137ff17109f2dfb18db8c5fd4c916b98c"),
}
NAMESPACE = "gemma5000-hygon-controller-v2"
PCI = "e525aa51a53bc8890d0419efa119adddd863277d64d6d15353456c15ef428fd5"
PINS = {
    WORKER: "51d39a0959f27e9f8493e2ff4bc0800bfdf9a34a7daad933ce53d5ab3a357807",
    ASSETS / "receipt.json": "eafe08d3893ed213252f2efa1a8231afaf1fdc0f8a103bde7df64e7e5a2433bf",
    LEGACY / "snapshot.py": "98b45c22130c1e39a14ebb7393d85f2a763ffc2417de35a4f57fa303f3f05b8a",
    LEGACY / "runtime_pci.py": "b42fa0870e69aa7ccf572f132939be3f024d58a7304b64d34ab618be502af401",
    LEGACY / "assigned_kfd.py": "270da1e9fbf1da0cb73759afaa582b1f30f355b20ab8535cf06bb97b168d21df",
    LEGACY / "core/miopen_wall.py": "f9283976125178412db8ffd5989eeaa9c04b82848fe53b5ee55e402d8e0cd968",
    LEGACY / "core/mount_observation.py": "28673f5b5b5d986c1a890ea69bb0a051340151dff23ea2ae7047038cfd8f811a",
    LEGACY / "core/maps_probe.py": "a832c2f29071a9e4f756bd16df1e5a5cd3df2f84db02b561ddc6506437a24121",
}
HOST = "/usr/local/python3.12/bin/python3"
APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
STEP_MINUTES = 230


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def encoded(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False) + "\n").encode()


def store(path, data):
    with path.open("xb") as stream:
        stream.write(encoded(data))
        stream.flush()
        os.fsync(stream.fileno())


def exact(path, pin):
    with path.open("rb") as stream:
        data = stream.read((1 << 20) + 1)
    need(0 < len(data) <= 1 << 20 and path.resolve(strict=True) == path
         and sha256(data).hexdigest() == pin, "frozen source differs")
    return data


def query(*args):
    return subprocess.check_output(args, text=True, env=dict(os.environ, TZ="UTC", LC_ALL="C"),
                                   timeout=12).splitlines()


def fields(text):
    return dict(part.split("=", 1) for part in text.split() if "=" in part)


def admission(arm):
    node, old, previous_label, _ = ARMS[arm]
    job, = map(fields, query("scontrol", "show", "job", PARENT, "--oneliner"))
    need(job["JobState"] == "RUNNING" and job["UserId"].endswith(f"({os.getuid()})"), "parent job differs")
    need(node in query("scontrol", "show", "hostnames", job["NodeList"]), "project node disappeared")
    seen = False
    expected_tres = "cpu=8,gres/dcu=8,mem=16G,node=1"
    for row in map(fields, query("scontrol", "show", "step", PARENT, "--oneliner")):
        handle = row.get("StepId", "")
        if not re.fullmatch(PARENT + r"\.\d+", handle):
            continue
        place = row["NodeList"]
        hosts = [place] if re.fullmatch(r"f\d+r\d+n\d+", place) else query("scontrol", "show", "hostnames", place)
        if node in hosts:
            need(handle == old and hosts == [node] and row["Name"] == previous_label
                 and row["State"] in ("RUNNING", "COMPLETING") and row["TRES"] == expected_tres and not seen,
                 "target has a different numbered holder")
            seen = True
    rows = [line.split("|") for line in query("sacct", "-nP", "-j", old,
            "-o", "JobIDRaw,JobName%100,State,ExitCode,NodeList,AllocTRES") if line.startswith(old + "|")]
    need(len(rows) == 1 and rows[0][1] == previous_label and rows[0][4:] == [node, expected_tres],
         "existing standby identity or resources differ")
    state = rows[0][2].split()[0].rstrip("+")
    need(state in ("RUNNING", "COMPLETING", "COMPLETED", "CANCELLED"), "old step state unclassified")
    return seen, state


def yield_standby(root, arm):
    _, old, _, _ = ARMS[arm]
    present, state = admission(arm)
    store(root / "standby-handoff-intent.json", dict(step=old, observed_present=present, state=state))
    if present and state == "RUNNING":
        subprocess.run(["scancel", old], stdin=subprocess.DEVNULL, check=True, timeout=12)
    deadline = time.monotonic() + 55
    while time.monotonic() < deadline:
        present, state = admission(arm)
        if not present and state in ("COMPLETED", "CANCELLED"):
            store(root / "standby-terminal.json", dict(step=old, actual_state=state, controller_step_absent=True))
            return
        time.sleep(1)
    raise TimeoutError("standby has no verified terminal release")


def device_snapshot(node):
    sys.path.insert(0, str(LEGACY))
    import snapshot

    snapshot.NODE = node
    value = snapshot.snapshot(False)
    need(sha256(json.dumps(value["pci"]).encode()).hexdigest() == PCI, "physical PCI roster changed")
    return value


def gpu(root, arm):
    node = ARMS[arm][0]
    owner = Path(__file__)
    grant = json.loads((root / "grant.json").read_bytes())
    need(grant["node"] == node and grant["arm"] == arm and grant["parent"] == PARENT, "GPU grant differs")
    before = device_snapshot(node)
    need(before["kfd_holder_count"] == 0, "preexisting KFD or owned device FD holder")
    store(root / "gpu-host-before.json", before)
    sys.path.insert(0, str(LEGACY / "core"))
    from miopen_wall import stage

    private = root / "miopen"
    data = stage(private, time.time() + 45)
    store(root / "miopen.json", data)
    mounts = [(p, p, "ro") for p in (ASSETS, INPUTS, BASE, DOMAIN, WORKER.parent, LEGACY, owner.parent)]
    mounts += [
        (root, root, "rw"),
        (PROJECT / "results/training-minicpm-hygon-processor-r2/cpu/runtime-site", Path("/minicpm-transformers"), "ro"),
        (PROJECT / "results/training-vlm-swift-offline-runtime-v1", Path("/swift-runtime"), "ro"),
        (Path("/opt/hyhal"), Path("/opt/hyhal"), "ro"),
        (private / "private-home", Path("/miopen-private-home-v4"), "rw"),
        (private / "provider/libMIOpen.so.1.0", Path("/opt/dtk/lib/libMIOpen.so.1.0"), "ro"),
    ]
    argv = [APPTAINER, "exec", "--rocm", "--no-mount", "home,cwd", "--pwd", "/"]
    for src, dst, mode in mounts:
        argv.extend(("--bind", f"{src}:{dst}:{mode}"))
    env = "/minicpm-transformers:/swift-runtime/site:" + str(DOMAIN / "framework")
    shell = ("set -euo pipefail; ulimit -c 0; source /opt/dtk/env.sh; "
             "unset PYTHONPYCACHEPREFIX XDG_CONFIG_HOME XDG_CACHE_HOME XDG_DATA_HOME; "
             "export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; "
             "test -z \"${LD_PRELOAD:-}${LD_AUDIT:-}${LD_PROFILE:-}\"; "
             "export HOME=/miopen-private-home-v4 MIOPEN_USER_DB_PATH=/miopen-private-home-v4/.config/miopen/user-db "
             "MIOPEN_CUSTOM_CACHE_DIR=/miopen-private-home-v4/.cache/miopen; "
             "export PYTHONPATH=" + shlex.quote(env) + "; exec " +
             shlex.join(["/usr/bin/python3", "-B", str(owner),
                         "inside", str(root), arm]))
    argv.extend((str(PROJECT / "containers/dtk26-sandbox-r1"), "/bin/bash", "--noprofile", "--norc", "-c", shell))
    os.chdir("/")
    os.execv(argv[0], argv)


def inside(root, arm):
    node = ARMS[arm][0]
    before = json.loads((root / "gpu-host-before.json").read_bytes())
    need(socket.gethostname().split(".")[0] == node
         and before["step"] == os.environ["SLURM_JOB_ID"] + "." + os.environ["SLURM_STEP_ID"]
         and before["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
         and 0 <= time.monotonic_ns() - before["monotonic_ns"] <= 60000000000
         and re.fullmatch(r"0|[1-9][0-9]*", os.environ.get("CUDA_VISIBLE_DEVICES", "")),
         "actual container/Slurm assignment differs")
    sys.path.insert(0, str(LEGACY))
    sys.path.insert(0, str(LEGACY / "core"))
    from assigned_kfd import assigned_kfd
    from miopen_wall import actual_process_import
    from runtime_pci import runtime_pci

    torch, miopen = actual_process_import(json.loads((root / "miopen.json").read_bytes()), time.time() + 45)
    pci = runtime_pci()
    need(pci in before["pci"] and torch.cuda.device_count() == 1, "assigned single HIP card differs")
    store(root / "runtime.json", dict(step=before["step"], pci=assigned_kfd(pci), miopen=miopen))
    # Start the frozen worker in this already verified effective process.
    import runpy

    grant = root / "grant.json"
    sys.argv = [str(WORKER), "--arm", arm, "--authority", str(grant), "--authority-sha", sha256(grant.read_bytes()).hexdigest()]
    runpy.run_path(str(WORKER), run_name="__main__")


def supervisor(root, arm):
    node = ARMS[arm][0]
    label = "gemma5000-" + root.name.rsplit("-", 1)[1][:12]
    entry = str(Path(__file__))
    base = ["srun", "--jobid=" + PARENT, "--exact", "--immediate=5", "--threads=1", "--cpu-bind=none",
            "--nodes=1", "--ntasks=1", "--nodelist=" + node]
    gpu_args = base + ["--cpus-per-task=8", "--mem=64000M", "--gres=dcu:1", "--time=" + str(STEP_MINUTES),
                       "--job-name=" + label + "-gpu", HOST, "-I", "-S", "-B", entry, "gpu", str(root), arm]
    yield_standby(root, arm)
    store(root / "srun-intent.json", dict(arm=arm, label=label, epoch=time.time(), argv=gpu_args))
    gpu_result = subprocess.run(gpu_args, stdin=subprocess.DEVNULL)
    result = dict(arm=arm, gpu_returncode=gpu_result.returncode, independent_zero_gres_post=None)
    if (root / "gpu-host-before.json").is_file():
        post_args = base + ["--cpus-per-task=2", "--mem=4096M", "--gres=none", "--time=1",
                            "--job-name=" + label + "-post", HOST, "-I", "-S", "-B", entry, "post", str(root), arm]
        post_result = subprocess.run(post_args, stdin=subprocess.DEVNULL)
        result["independent_zero_gres_post"] = post_result.returncode
    store(root / "controller-terminal.json", result)


def validate_refs(refs):
    need(set(refs) == set(ARMS), "exact joint arm dispatch required")
    need(len(set(refs.values())) == len(ARMS) and all(re.fullmatch("[0-9a-f]{32}", x) for x in refs.values()),
         "two distinct original result identities required")


def launch(source, packet):
    refs = packet["arms"]
    validate_refs(refs)
    for path, pin in PINS.items():
        exact(path, pin)
    for arm in ARMS:
        admission(arm)
    parent = PROJECT / "incoming" / NAMESPACE
    parent.mkdir(mode=0o700)
    entry = parent / "owner.py"
    exact_source = source.encode()
    with entry.open("xb") as stream:
        stream.write(exact_source)
        stream.flush()
        os.fsync(stream.fileno())
    a = json.loads(exact(ASSETS / "receipt.json", PINS[ASSETS / "receipt.json"]))
    epoch = time.time()
    scopes = {}
    for arm, req in refs.items():
        node, predecessor, _, checkpoint = ARMS[arm]
        path = PROJECT / "results" / ("gemma-textvqa-val5000-" + req)
        path.mkdir(mode=0o700)
        grant = dict(request=req, arm=arm, parent=PARENT, node=node, gold_allowed=False,
                     root_single_native_arm=True, independent_current_runtime=True, vendor="HYGON_HIP",
                     authorized_start_epoch=epoch, deadline_epoch=epoch + (STEP_MINUTES - 2) * 60,
                     checkpoint_SHA256=checkpoint, runtime=dict(effective_provider_SHA256=a["provider_source_SHA256"]),
                     identity_SHA256="c3e42949ca5d35b655995e4991d8f73a12f12f8da7d1428881f1258d3e0b1886",
                     question_projection_SHA256="1d247d3e670aebfd02508383239c48d3a97514e2f0dc37712ae7946f18c4387c",
                     media_readback_SHA256="25d43517b313e1a7d23dcec8107d0c9eb107597b0a471d98aac2f2c600845f3a",
                     media_bytes_and_64_train_disjoint_verified=True)
        store(path / "grant.json", grant)
        scopes[arm] = dict(request=req, node=node, standby_predecessor=predecessor, root=str(path))
    store(parent / "intent.json", dict(transport=packet["transport"], publication=packet["publication"],
                                       source_SHA256=sha256(exact_source).hexdigest(), scopes=scopes))
    for arm, row in scopes.items():
        root = Path(row["root"])
        with (root / "owner.log").open("xb") as stream:
            child = subprocess.Popen([HOST, "-I", "-S", "-B", str(entry), "supervise", str(root), arm],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     cwd=parent, start_new_session=True)
        row["controller_PID"] = child.pid
        store(root / "controller-launch.json", row)
    store(parent / "launch.json", scopes)
    print(json.dumps(dict(request=packet["transport"], scopes=scopes), sort_keys=True), flush=True)


def local(publication, claim_path):
    from run_hygon_bound_payload import document, send
    from stage_sdxl_official_text_encoder import LOCAL, save, transport
    from tuning_queue import user_held_nodes

    need(re.fullmatch("[0-9a-f]{40}", publication), "exact publication required")
    need(not ({row[0] for row in ARMS.values()} & user_held_nodes()), "target is reserved")
    source = Path(__file__).read_text(encoding="utf8")
    claim = json.loads(claim_path.read_bytes())
    need(claim["controller_SHA256"] == sha256(source.encode()).hexdigest(), "claim source differs")
    validate_refs(claim["arm_requests"])
    req = uuid4().hex
    payload = dict(transport=req, publication=publication, arms=claim["arm_requests"])
    namespace = LOCAL / ("gemma5000-actual-dispatch-" + req)
    namespace.mkdir()
    save(namespace / "intent.json", document(payload))
    program = ("OWNER_SOURCE=" + repr(source) + "\n"
               "ns={'__name__':'frozen_gemma_owner'}\n"
               "exec(compile(OWNER_SOURCE,'gemma-owner','exec'),ns)\n"
               "import json,sys\nns['launch'](OWNER_SOURCE,json.load(sys.stdin))\n")
    outcome = send(transport(), request=req, program=program, data=document(payload), send_token=namespace / "send.json",
                   authority_seconds=22, outcome_seconds=80)
    save(namespace / "transport.json", document(outcome))
    print(json.dumps(outcome.get("response") or dict(request=req, outcome=outcome["remote_outcome"]), sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("local", "supervise", "gpu", "inside", "post"))
    parser.add_argument("path", type=Path)
    parser.add_argument("value")
    args = parser.parse_args()
    if args.mode == "local":
        local(args.value, args.path)
    else:
        root, arm = args.path, args.value
        if args.mode == "post":
            after = device_snapshot(ARMS[arm][0])
            before = json.loads((root / "gpu-host-before.json").read_bytes())
            need(after["boot_id"] == before["boot_id"] and after["pci"] == before["pci"], "post inventory changed")
            store(root / "independent-post.json", after)
            need(after["kfd_holder_count"] == 0, "device holder remains after GPU step")
        else:
            {"supervise": supervisor, "gpu": gpu, "inside": inside}[args.mode](root, arm)


if __name__ == "__main__":
    main()
