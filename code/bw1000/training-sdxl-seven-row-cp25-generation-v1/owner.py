"""Run the independent native SDXL CP25 reload and six retained-input slots."""

from base64 import b64decode
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
IMAGE = ROOT / "containers/dtk26-sandbox-r1"
OLD = ROOT / "results/sdxl-cc0-cp25-pairs-fp32-94f0acaeec61/durable/pair-once"
CKPT = ROOT / "results/sdxl-seven-row-native-full25-ca9dab66b1504d869c9facdce00e8495/durable/once/continuous/checkpoint-25"
SOURCES = {"owner.py", "base_owner.py", "placement.py", "native.py", "comparison.py", "checkpoint.py",
           "plan.py", "scheduler_bridge.py", "PLAN.json", "training-result.json", "r33-result.json"}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def scope(request):
    need(re.fullmatch(r"[a-f0-9]{32}", request), "Invalid seven-row evaluation request")
    return ROOT / "results" / ("sdxl-seven-cp25-six-" + request)


def stamp():
    meta = IMAGE.lstat()
    need(IMAGE.is_dir() and IMAGE.resolve(strict=True) == IMAGE, "Invalid runtime directory")
    return [meta.st_ino, meta.st_size, meta.st_mtime_ns, meta.st_ctime_ns]


def start(payload, claim_sha, revision):
    raw = b64decode(payload["claim"], validate=True)
    claim = json.loads(raw)
    need(sha256(raw).hexdigest() == claim_sha and os.getuid() == 154459 and re.fullmatch(r"[a-f0-9]{40}", revision)
         and (claim["parent"], claim["node"], claim["planned_new_slots"]) == ("1103606", "f13r1n19", 6)
         and claim["GPU_GO"] is True and claim["image_stamp"] == stamp(), "Invalid GPU evaluation claim")
    code = {name: b64decode(value, validate=True) for name, value in payload["files"].items()}
    need(set(code) == SOURCES and {k: sha256(v).hexdigest() for k, v in code.items()} == claim["source"],
         "Frozen evaluation payload differs")
    for name in ("user_hold", "infiniops_hold", "ordinary_roster"):
        body = b64decode(payload[name], validate=True)
        roster = json.loads(body)
        nodes = roster["nodes"] if name != "ordinary_roster" else [
            entry["predecessor"]["node"] for entry in roster["policies"]]
        need(sha256(body).hexdigest() == claim[name] and claim["node"] not in nodes, "Evaluation node is excluded")
    root = scope(claim["request"])
    root.mkdir(mode=0o700)
    for name, content in {**code, "claim.json": raw}.items():
        with (root / name).open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    with (root / "owner.log").open("xb") as out, (root / "owner.err").open("xb") as err:
        child = subprocess.Popen(["/usr/local/python3.12/bin/python3", "-B", str(root / "owner.py"), "drive", str(root)],
                                 stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True)
    stat = (Path("/proc") / str(child.pid) / "stat").read_text().rsplit(")", 1)[1].split()
    receipt = dict(evaluation_request=claim["request"], publication=revision, pid=child.pid, startticks=int(stat[19]),
                   host_boot_SHA256=sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest())
    with (root / "launch.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, sort_keys=True)
    return receipt


def compute(root, claim):
    import base_owner as base
    import checkpoint

    number = os.environ.get("SLURM_STEP_ID", "")
    need(number.isdecimal() and os.environ.get("SLURM_JOB_ID") == base.PARENT
         and socket.gethostname().split(".")[0] == base.NODE and claim["image_stamp"] == stamp(),
         "Wrong original evaluation context")
    pre = json.loads(base.bounded(root / "pre.json"))["actual"]
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    need(boot == pre["boot_id"], "The compute node boot changed after preflight")
    timing = json.loads(base.bounded(root / "epoch.json"))
    own = base.wire(dict(request=claim["request"], step=base.PARENT + "." + number, node=base.NODE,
                         boot=boot, pci=sorted(pre["pci"]), GPU_GO=True, plan_SHA256=claim["source"]["PLAN.json"],
                         output="/durable/once", gpu_count=1, CP25_SHA256=checkpoint.ADAPTER_SHA, **timing))
    base.write(root / "OWNER.json", own)
    durable = root / "durable"
    durable.mkdir(mode=0o700)
    shell = (
        'set -euo pipefail; ulimit -c 0; source /opt/dtk/env.sh >&2; '
        'unset PYTHONPYCACHEPREFIX MIOPEN_SYSTEM_DB_PATH MIOPEN_LOCKFILE_DIR MIOPEN_LOCKFILE_PATH '
        'XDG_CONFIG_HOME XDG_CACHE_HOME XDG_DATA_HOME; '
        'export PYTHONPATH=/training-runtime/site PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 '
        'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MODELSCOPE_OFFLINE=1 '
        'HOME=/tmp HF_HOME=/tmp/hf OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1; exec /usr/bin/python3 -B -u "$@"'
    )
    with tempfile.TemporaryDirectory(prefix="sdxl-seven-cp25-", dir="/tmp") as scratch:
        base.write(Path(scratch) / ".sdxl-owner-request", (claim["request"] + "\n").encode())
        mounts = (
            (root, "/scope", "ro"), (base.PIPE / "source", "/first-update-source", "ro"),
            (base.PIPE / "pipeline", "/official-sdxl", "ro"), (OLD, "/original-2762", "ro"),
            (CKPT, "/seven-cp25", "ro"), (base.RUNTIME, "/training-runtime", "ro"),
            (durable, "/durable", "rw"), (Path(scratch), "/tmp", "rw"), (Path("/usr/local/hyhal"), "/opt/hyhal", "ro"),
        )
        cmd = [base.APP, "exec", "--rocm", "--contain", "--no-mount", "home,cwd", "--pwd", "/"]
        for host, guest, mode in mounts:
            cmd += ["--bind", f"{host}:{guest}:{mode}"]
        cmd += [str(IMAGE), "/bin/bash", "--noprofile", "--norc", "-c", shell, "sdxl-seven-cp25",
                "/scope/native.py", "run", "--request", claim["request"], "--authority", "/scope/OWNER.json",
                "--authority-sha", sha256(own).hexdigest(), "--plan", "/scope/PLAN.json", "--r33-proof", "/scope/r33-result.json",
                "--training-proof", "/scope/training-result.json", "--original", "/original-2762", "--pipeline", "/official-sdxl",
                "--pipeline-manifest", "/first-update-source/pipeline.json", "--asset-source", "/first-update-source",
                "--checkpoint-manifest", "/seven-cp25/genmlu-checkpoint.json", "--checkpoint-manifest-sha", checkpoint.CHECKPOINT_SHA,
                "--adapter", "/seven-cp25/pytorch_lora_weights.safetensors", "--adapter-sha", checkpoint.ADAPTER_SHA,
                "--output", "/durable/once"]
        return subprocess.run(cmd, stdin=subprocess.DEVNULL, timeout=1760).returncode


def wait_report(path, read):
    deadline = time.monotonic() + 20
    while True:
        try:
            return json.loads(read(path))
        except (FileNotFoundError, json.JSONDecodeError):
            left = deadline - time.monotonic()
            if left <= 0:
                raise
            time.sleep(min(left, 0.25))


def drive(root, claim):
    import base_owner as base
    import checkpoint
    import comparison
    import placement
    import plan

    label = "sdxl-seven-cp25-six-" + claim["request"][:12]
    outcome = dict(request=claim["request"], passed=False, clean_post=False, planned_slots=6)
    try:
        frozen, plan_sha = plan.frozen(root / "PLAN.json")
        plan.original_run(root / "r33-result.json")
        training = json.loads(plan.read(root / "training-result.json", 64 << 10, checkpoint.TRAIN_PROOF))
        raw = plan.read(CKPT / checkpoint.MANIFEST, checkpoint.MANIFEST_BYTES, checkpoint.CHECKPOINT_SHA)
        checkpoint.verify(training, json.loads(raw))
        plan.read(CKPT / checkpoint.MEMBER, checkpoint.ADAPTER_BYTES, checkpoint.ADAPTER_SHA)
        _, old = comparison.original(OLD, frozen, plan_sha)
        comparison.old_noise(OLD, frozen, old)
        base.allocation(placement.run)
        pre, outcome["pre_step"] = placement.snapshot(root, label, "pre")
        base.allocation(placement.run)
        need(not placement.accounting(label), "Existing evaluation step for same request")
        now = time.time()
        base.write(root / "epoch.json", base.wire(dict(epoch=now, deadline=now + 1800)))
        cmd = ["srun", "--threads=1", "--exact", "--immediate=8", "--jobid=" + base.PARENT, "--nodes=1",
               "--ntasks=1", "--nodelist=" + base.NODE, "--cpus-per-task=8", "--mem=64000M", "--gres=dcu:1",
               "--time=00:30:00", "--job-name=" + label, base.HOST, "-B", str(root / "owner.py"), "compute", str(root)]
        with (root / "gpu.log").open("xb") as out, (root / "gpu.err").open("xb") as err:
            rc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=1810).returncode
        step = placement.terminal_row(label)
        outcome.update(gpu=step, rc=rc)
        post, outcome["post_step"] = placement.snapshot(root, label, "post")
        outcome["clean_post"] = pre["boot_id"] == post["boot_id"] and pre["pci"] == post["pci"]
        output = root / "durable/once"
        result = wait_report(output / "result.json", placement.bounded)
        outcome["result"] = result
        need(result["request"] == claim["request"] and result["passed"] is True and result["facts"]["step"] == step[0]
             and step[2:4] == ["COMPLETED", "0:0"] and outcome["clean_post"] and rc == 0, "Native evaluation did not pass")
        outcome["passed"] = True
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        outcome.update(error_type=type(error).__name__, error_SHA256=sha256(str(error).encode()).hexdigest())
    base.write(root / "outcome.json", base.wire(outcome))


if __name__ == "__main__":
    mode, path = sys.argv[1:]
    root = Path(path)
    claim = json.loads((root / "claim.json").read_bytes())
    need(root == scope(claim["request"]), "Wrong dispatch namespace")
    if mode == "compute":
        raise SystemExit(compute(root, claim))
    need(mode == "drive", "Unknown controller mode")
    drive(root, claim)
