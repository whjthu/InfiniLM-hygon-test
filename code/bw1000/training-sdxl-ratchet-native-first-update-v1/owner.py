"""Run one native ratchet update on an admitted DCU and preserve its exact result."""

from base64 import b64decode
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
PARENT, NODE = "1103606", "f13r1n19"
HOST = "/usr/local/python3.12/bin/python3"
APP = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
PIPE = ROOT / "results/sdxl-official-pipeline18-verify-77973a00e2004b8cb79c38cce05b6eb9"
FRAME = ROOT / "results/training-framework-bd24ec3-v1/framework/generation/src"
STOCK = ROOT / "incoming/SDXL-style18-apache-new-candidate-b3e855-v1/examples/text_to_image/train_text_to_image_lora_sdxl.py"
DATA = ROOT / "results/sdxl-cc0-ratchet-native-imagefolder-5a239b8df9b0458e81ce85ab2245b84a/imagefolder"
CACHE = ROOT / "results/sdxl-ratchet-conditioning-63f6764307174edbb2cd8006961feb3c/cache/conditions.safetensors"
RUNTIME = ROOT / "results/training-t06-sdxl-runtime-v1"
MANIFEST = "b0a2515ad9a6422d83991788f6af7749bc50812ad0b4e028e52b86350c519175"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def wire(row):
    return (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode()


def pin(raw):
    return {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}


def bounded(path, cap=256 << 10):
    require(path.is_file() and not path.is_symlink(), "Expected a regular scope artifact")
    with path.open("rb") as stream:
        raw = stream.read(cap + 1)
    require(0 < len(raw) <= cap, "Scope artifact byte extent differs")
    return raw


def write(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def phase_ticket(root):
    data = json.loads(bounded(root / "claim.json"))
    require(re.fullmatch(r"[a-f0-9]{32}", data["request"]) and data["node"] == NODE and data["parent"] == PARENT
            and root.name == "sdxl-ratchet-first-native-" + data["request"], "Wrong native ratchet scope")
    return data


def allocation(query):
    def fields(line):
        return dict(p.split("=", 1) for p in line.split() if "=" in p)

    def members(expr):
        if re.fullmatch(r"f\d+r\d+n\d+", expr):
            return {expr}
        return set(query("scontrol", "show", "hostnames", expr))

    [job] = map(fields, query("scontrol", "show", "job", PARENT, "-o"))
    [queue] = query("squeue", "-h", "-j", PARENT, "-o", "%i|%T|%N")
    handle, state, nodes = queue.split("|")
    expected = members(job["NodeList"])
    require(job["JobId"] == handle == PARENT and job["JobState"] == state == "RUNNING"
            and job["UserId"].endswith(f"({os.getuid()})") and "gres/dcu=320" in job["AllocTRES"].split(",")
            and members(nodes) == expected and NODE in expected and len(expected) == 40, "Owned allocation differs")
    for row in map(fields, query("scontrol", "show", "step", PARENT, "-o")):
        if re.fullmatch(PARENT + r"\.[0-9]+", row["StepId"]):
            require(NODE not in members(row["NodeList"]), "A controller step already occupies the ratchet node")
    for line in query("squeue", "--steps", "-h", "-j", PARENT, "-o", "%i|%N"):
        step, nodes = line.split("|")
        if re.fullmatch(PARENT + r"\.[0-9]+", step):
            require(NODE not in members(nodes), "A queued step already occupies the ratchet node")


def compute(root):
    claim = phase_ticket(root)
    step = os.environ.get("SLURM_STEP_ID", "")
    require(step.isdecimal() and os.environ.get("SLURM_JOB_ID") == PARENT and socket.gethostname().split(".")[0] == NODE,
            "Expected the owned numbered GPU step")
    before = json.loads(bounded(root / "pre.json"))["actual"]
    require(before["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip(), "Device boot changed")
    exact = wire(dict(request=claim["request"], step=PARENT + "." + step, boot=before["boot_id"], pci=before["pci"]))
    write(root / "DEVICE.json", exact)
    scratch = Path(tempfile.mkdtemp(prefix="sdxl-ratchet-native-" + claim["request"][:12] + "-", dir="/tmp"))
    durable = root / "durable"
    durable.mkdir(mode=0o700)
    write(scratch / ".sdxl-owner-request", (claim["request"] + "\n").encode())
    mounts = ((root / "source", "/scope", "ro"), (root, "/owner", "ro"), (PIPE / "source", "/pipeline-spec", "ro"),
              (PIPE / "pipeline", "/official-sdxl", "ro"), (STOCK, "/stock-trainer.py", "ro"),
              (FRAME, "/framework", "ro"), (DATA, "/ratchet-input", "ro"), (RUNTIME, "/training-runtime", "ro"),
              (durable, "/durable", "rw"), (scratch, "/tmp", "rw"), (Path("/usr/local/hyhal"), "/opt/hyhal", "ro"))
    cmd = [APP, "exec", "--rocm", "--contain", "--no-mount", "home,cwd", "--pwd", "/"]
    for local, inside, mode in mounts:
        cmd += ["--bind", f"{local}:{inside}:{mode}"]
    shell = ("set -euo pipefail; ulimit -c 0; source /opt/dtk/env.sh >&2; "
             "unset PYTHONPYCACHEPREFIX MIOPEN_SYSTEM_DB_PATH MIOPEN_LOCKFILE_DIR MIOPEN_LOCKFILE_PATH "
             "XDG_CONFIG_HOME XDG_CACHE_HOME XDG_DATA_HOME; "
             "export PYTHONPATH=/training-runtime/site PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MODELSCOPE_OFFLINE=1 "
             "HOME=/tmp HF_HOME=/tmp/hf OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1; "
             "export SDXL_SINGLE_DCU_OWNER_REQUEST=\"$1\"; shift; exec /usr/bin/python3 -B -u \"$@\"")
    argv = [*cmd, str(ROOT / "containers/dtk26-sandbox-r1"), "/bin/bash", "--noprofile", "--norc", "-c", shell,
            "sdxl-ratchet", claim["request"], "/scope/device.py", pin(exact)["SHA256"], "run", "--request", claim["request"],
            "--pipeline", "/official-sdxl", "--pipeline-manifest", "/pipeline-spec/pipeline.json", "--pipeline-manifest-sha",
            MANIFEST, "--framework", "/framework", "--original-trainer", "/stock-trainer.py",
            "--input", "/ratchet-input", "--work", "/durable/once"]
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL, timeout=1760).returncode
    finally:
        shutil.rmtree(scratch)


def drive(root):
    import placement

    claim = phase_ticket(root)
    label = "sdxl-ratchet-update-" + claim["request"][:12]
    outcome = dict(request=claim["request"], gpu_step=None, passed=False, clean_post=False, actual_optimizer_updates=None)
    try:
        allocation(placement.run)
        before, outcome["pre_step"] = placement.snapshot(root, label, "pre")
        allocation(placement.run)
        require(not placement.accounting(label), "Ratchet scope was previously used")
        cmd = ["srun", "--threads=1", "--exact", "--immediate=8", "--jobid=" + PARENT, "--nodes=1", "--ntasks=1",
               "--nodelist=" + NODE, "--cpus-per-task=8", "--mem=64000M", "--gres=dcu:1", "--time=00:30:00",
               "--job-name=" + label, HOST, "-B", str(root / "owner.py"), "--compute", str(root)]
        with (root / "gpu.log").open("xb") as out, (root / "gpu.err").open("xb") as err:
            result = subprocess.run(cmd, stdout=out, stderr=err, stdin=subprocess.DEVNULL, timeout=1810)
        row = placement.terminal_row(label)
        outcome.update(gpu_step=row[0], gpu_accounting=row, rc=result.returncode)
        after, outcome["post_step"] = placement.snapshot(root, label, "post")
        outcome["clean_post"] = before["boot_id"] == after["boot_id"] and before["pci"] == after["pci"]
        native = root / "durable/once"
        data = json.loads(bounded(native / "result.json"))
        outcome["actual_optimizer_updates"] = data["actual_optimizer_updates"]
        outcome["native_result"] = data
        require(result.returncode == 0 and row[2:4] == ["COMPLETED", "0:0"] and row[5] == NODE
                and "gres/dcu=1" in row[6].split(",") and outcome["clean_post"] is True
                and data["state"] == "NATIVE_FIRST_UPDATE_PASS" and data["request"] == claim["request"]
                and data["actual_optimizer_updates"] == 1, "Native ratchet update not confirmed")
        forward = bounded(native / "native/before-forward.json")
        require(pin(forward)["SHA256"] == data["forward_SHA256"], "The native operand readback differs")
        outcome["native_forward_role"] = json.loads(forward)["role"]
        for name, expected in data["checkpoint_SHA256"].items():
            require(Path(name).name == name and pin(bounded(native / "native/checkpoint-1" / name, 64 << 20))["SHA256"] == expected,
                    "New checkpoint readback differs")
        outcome["passed"] = True
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        outcome.update(error_type=type(error).__name__, error_SHA256=pin(str(error).encode())["SHA256"])
    write(root / "outcome.json", wire(outcome))


def start(payload, claim_sha, revision):
    raw = b64decode(payload["claim"], validate=True)
    claim = json.loads(raw)
    require(os.getuid() == 154459 and pin(raw)["SHA256"] == claim_sha and re.fullmatch(r"[a-f0-9]{40}", revision)
            and re.fullmatch(r"[a-f0-9]{32}", claim["request"]) and claim["parent"] == PARENT and claim["node"] == NODE
            and claim["GPU_GO"] is claim["training_GO"] is True and claim["planned_updates"] == 1, "Invalid ratchet authority")
    files = {name: b64decode(value, validate=True) for name, value in payload["files"].items()}
    require({name: pin(raw) for name, raw in files.items()} == claim["source"]
            and set(files) == {"owner.py", "placement.py", "run.py", "device.py", "sdxl_cc0_witness.py", "ratchet_input.py",
                               "SOURCE_FILES.json"}, "Ratchet source packet differs")
    for key in ("user_hold", "infiniops_hold", "ordinary_roster"):
        body = b64decode(payload[key], validate=True)
        data = json.loads(body)
        nodes = [row["predecessor"]["node"] for row in data["policies"]] if key == "ordinary_roster" else data["nodes"]
        require(pin(body) == claim[key] and NODE not in nodes, "Ratchet node is excluded from project dispatch")
    require(pin(bounded(CACHE, 2 << 20)) == claim["conditioning_cache"], "Ratchet cache identity changed")
    require(pin(bounded(DATA / "metadata.jsonl", 4096))["SHA256"] == claim["imagefolder_metadata_SHA256"], "ImageFolder differs")
    root = ROOT / "results" / ("sdxl-ratchet-first-native-" + claim["request"])
    root.mkdir(mode=0o700)
    write(root / "claim.json", raw)
    (root / "source").mkdir(mode=0o700)
    for name, body in files.items():
        write((root if name in {"owner.py", "placement.py"} else root / "source") / name, body)
    with (root / "owner.log").open("xb") as out, (root / "owner.err").open("xb") as err:
        process = subprocess.Popen([HOST, "-B", str(root / "owner.py"), "--drive", str(root)],
                                   stdout=out, stderr=err, stdin=subprocess.DEVNULL, start_new_session=True)
    stat = (Path("/proc") / str(process.pid) / "stat").read_text().rsplit(")", 1)[1].split()
    launch = dict(request=claim["request"], pid=process.pid, startticks=int(stat[19]), publication=revision,
                  host_boot_SHA256=pin(Path("/proc/sys/kernel/random/boot_id").read_bytes())["SHA256"])
    write(root / "launch.json", wire(launch))
    return launch


if __name__ == "__main__":
    if sys.argv[1:2] == ["--drive"]:
        drive(Path(sys.argv[2]))
    elif sys.argv[1:2] == ["--compute"]:
        raise SystemExit(compute(Path(sys.argv[2])))
    else:
        print(wire(start(json.loads(sys.stdin.buffer.read(384000)), *BINDING)).decode(), end="", flush=True)
