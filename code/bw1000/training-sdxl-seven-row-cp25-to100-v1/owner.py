"""Own the seven-row SDXL native continuity and recovery step."""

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
SOURCE = {"base_owner.py", "placement.py", "owner.py", "device.py", "run.py", "derive.py", "input_binding.py", "bridge.py", "verify.py", "render_backend.py", "compare_cp20.py", "archive.json"}


def scope_path(request):
    if not re.fullmatch(r"[a-f0-9]{32}", request) or request.startswith("ca9dab66b150"):
        raise ValueError("Invalid seven-row request")
    return ROOT / "results" / ("sdxl-seven-row-native-cp25-to100-" + request)


def result_after_terminal(path, read, timeout=20):
    """Allow shared-file visibility to settle after the exact Slurm step ends."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            return json.loads(read(path))
        except (FileNotFoundError, json.JSONDecodeError):
            left = deadline - time.monotonic()
            if left <= 0:
                raise
            time.sleep(min(0.25, left))


def read_result(path):
    if path.is_symlink():
        raise ValueError("Unexpected result symlink")
    with path.open("rb") as stream:
        raw = stream.read((128 << 10) + 1)
    if len(raw) > 128 << 10:
        raise ValueError("Unexpected result size")
    return raw


def stage_path(ticket):
    if not re.fullmatch(r"[a-f0-9]{32}", ticket["input_scope"]):
        raise ValueError("Invalid input scope")
    return ROOT / "results" / ("sdxl-seven-row-native-ingress-" + ticket["input_scope"])


def verify_image(ticket):
    stamp = IMAGE.lstat()
    if IMAGE.resolve(strict=True) != IMAGE or not IMAGE.is_dir() or [
        stamp.st_ino, stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns,
    ] != ticket["image_stamp"]:
        raise ValueError("DTK image identity differs from its verified provider")


def launch_owner(payload, claim_sha, revision):
    raw = b64decode(payload["claim"], validate=True)
    ticket = json.loads(raw)
    if (sha256(raw).hexdigest() != claim_sha or os.getuid() != 154459 or not re.fullmatch(r"[a-f0-9]{40}", revision)
            or (ticket["parent"], ticket["node"], ticket["planned_updates"], ticket["resume_from"]) !=
            ("1103606", "f13r1n19", 75, 25) or ticket["GPU_GO"] is not True or ticket["cp25_to100_continuation_GO"] is not True):
        raise ValueError("Wrong seven-row dispatch authority")
    files = {name: b64decode(value, validate=True) for name, value in payload["files"].items()}
    if set(files) != SOURCE or {name: sha256(content).hexdigest() for name, content in files.items()} != ticket["source"]:
        raise ValueError("Wrong seven-row source packet")
    for key in ("user_hold", "infiniops_hold", "ordinary_roster"):
        body = b64decode(payload[key], validate=True)
        row = json.loads(body)
        nodes = row["nodes"] if key != "ordinary_roster" else [p["predecessor"]["node"] for p in row["policies"]]
        if sha256(body).hexdigest() != ticket[key] or ticket["node"] in nodes:
            raise ValueError("Node excluded by a frozen roster")
    verify_image(ticket)
    staged = stage_path(ticket)
    if sha256(read_result(staged / "input.json")).hexdigest() != ticket["input_receipt_SHA256"]:
        raise ValueError("Staged input receipt differs")
    root = scope_path(ticket["request"])
    root.mkdir(mode=0o700)
    for name, content in {**files, "claim.json": raw}.items():
        with (root / name).open("xb") as stream:
            stream.write(content)
    with (root / "owner.log").open("xb") as out, (root / "owner.err").open("xb") as err:
        proc = subprocess.Popen(["/usr/local/python3.12/bin/python3", "-B", str(root / "owner.py"), "--drive", str(root)],
                                stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True)
    stat = (Path("/proc") / str(proc.pid) / "stat").read_text().rsplit(")", 1)[1].split()
    receipt = dict(training_request=ticket["request"], publication=revision, pid=proc.pid, startticks=int(stat[19]),
                   host_boot_SHA256=sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest())
    with (root / "launch.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, sort_keys=True)
    return receipt


def compute(root, ticket):
    import base_owner as base

    verify_image(ticket)
    step = os.environ.get("SLURM_STEP_ID", "")
    base.require(step.isdecimal() and os.environ.get("SLURM_JOB_ID") == base.PARENT
                 and socket.gethostname().split(".")[0] == base.NODE, "Wrong numbered GPU step")
    before = json.loads(base.bounded(root / "pre.json"))["actual"]
    base.require(before["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip(), "Node boot differs")
    own = base.wire(dict(request=ticket["request"], step=base.PARENT + "." + step,
                         boot=before["boot_id"], pci=before["pci"]))
    base.write(root / "DEVICE.json", own)
    durable = root / "durable"
    durable.mkdir(mode=0o700)
    stage = stage_path(ticket)
    shell = (
        'set -euo pipefail; ulimit -c 0; source /opt/dtk/env.sh >&2; '
        'unset PYTHONPYCACHEPREFIX MIOPEN_SYSTEM_DB_PATH MIOPEN_LOCKFILE_DIR MIOPEN_LOCKFILE_PATH '
        'XDG_CONFIG_HOME XDG_CACHE_HOME XDG_DATA_HOME; '
        'export PYTHONPATH=/training-runtime/site PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 '
        'MODELSCOPE_OFFLINE=1 HOME=/tmp HF_HOME=/tmp/hf OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1; '
        'export SDXL_SINGLE_DCU_OWNER_REQUEST="$1" SDXL_CONTINUATION100_HOST_RESULT="$2"; shift 2; exec /usr/bin/python3 -B -u "$@"'
    )
    with tempfile.TemporaryDirectory(prefix="sdxl-seven-row-", dir="/tmp") as scratch:
        base.write(Path(scratch) / ".sdxl-owner-request", (ticket["request"] + "\n").encode())
        original = ROOT / "results/sdxl-seven-row-native-full25-ca9dab66b1504d869c9facdce00e8495/durable/once/continuous"
        mounts = (
            (original, original.as_posix(), "ro"),
            (root, "/scope", "ro"), (root, "/owner", "ro"), (base.PIPE / "source", "/pipeline-spec", "ro"),
            (base.PIPE / "pipeline", "/official-sdxl", "ro"), (base.STOCK, "/stock-trainer.py", "ro"),
            (base.FRAME, "/framework", "ro"), (stage, "/inputs", "ro"), (base.RUNTIME, "/training-runtime", "ro"),
            (durable, "/durable", "rw"), (Path(scratch), "/tmp", "rw"), (Path("/usr/local/hyhal"), "/opt/hyhal", "ro"),
        )
        cmd = [base.APP, "exec", "--rocm", "--contain", "--no-mount", "home,cwd", "--pwd", "/"]
        for host, guest, mode in mounts:
            cmd += ["--bind", f"{host}:{guest}:{mode}"]
        cmd += [str(IMAGE), "/bin/bash", "--noprofile", "--norc", "-c", shell, "sdxl-seven",
                ticket["request"], str(root / "durable/once/result.json"), "/scope/device.py", base.pin(own)["SHA256"], "run", "--request", ticket["request"],
                "--pipeline", "/official-sdxl", "--pipeline-manifest", "/pipeline-spec/pipeline.json",
                "--firstupdate-source", "/pipeline-spec", "--framework", "/framework", "--original-trainer",
                "/stock-trainer.py", "--input", "/inputs/imagefolder", "--input-proof", "/inputs/input.json",
                "--input-proof-sha", ticket["input_receipt_SHA256"], "--image-id", ticket["image_id"],
                "--resume-step", "25", "--original", str(original), "--archive", "/scope/archive.json", "--work", "/durable/once"]
        return subprocess.run(cmd, stdin=subprocess.DEVNULL, timeout=1760).returncode


def drive(root, ticket):
    import base_owner as base
    import input_binding
    import placement

    label = "sdxl-seven-cp25to100-" + ticket["request"][:12]
    report = dict(request=ticket["request"], gpu_step=None, passed=False, clean_post=False, planned_updates=75)
    try:
        verify_image(ticket)
        stage = stage_path(ticket)
        data = input_binding.bind_data(stage / "imagefolder", stage / "input.json", ticket["input_receipt_SHA256"])
        base.require(data["tree_sha256"] == ticket["input_tree_SHA256"], "Wrong input tree")
        base.allocation(placement.run)
        before, report["pre_step"] = placement.snapshot(root, label, "pre")
        base.allocation(placement.run)
        base.require(not placement.accounting(label), "Request already has numbered accounting")
        cmd = ["srun", "--threads=1", "--exact", "--immediate=8", "--jobid=" + base.PARENT, "--nodes=1",
               "--ntasks=1", "--nodelist=" + base.NODE, "--cpus-per-task=8", "--mem=64000M", "--gres=dcu:1",
               "--time=00:30:00", "--job-name=" + label, base.HOST, "-B", str(root / "owner.py"), "--compute", str(root)]
        base.write(root / "gpu-once-intent.json", base.wire(dict(request=ticket["request"], label=label,
                   argv_SHA256=sha256(base.wire(cmd)).hexdigest(), replay_permitted=False)))
        report["GPU_attempted"] = True
        with (root / "gpu.log").open("xb") as out, (root / "gpu.err").open("xb") as err:
            rc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=1810).returncode
        gpu = placement.terminal_row(label)
        report.update(gpu_step=gpu[0], gpu_accounting=gpu, rc=rc)
        after, report["post_step"] = placement.snapshot(root, label, "post")
        report["clean_post"] = before["boot_id"] == after["boot_id"] and before["pci"] == after["pci"]
        native = result_after_terminal(root / "durable/once/result.json", read_result)
        report["native_result"] = native
        base.require(rc == 0 and gpu[2:4] == ["COMPLETED", "0:0"] and gpu[5] == base.NODE
                     and "gres/dcu=1" in gpu[6].split(",") and report["clean_post"]
                     and native["request"] == ticket["request"] and native["passed"] is True
                     and (native["source_checkpoint_step"], native["final_step"], native["actual_updates"]) == (25, 100, 75)
                     and native["restored_full_state_exact"] and native["independent_cpu_reopen_required"]
                     and native["input_rows"] == 7 and native["input_tree_SHA256"] == ticket["input_tree_SHA256"]
                     and native["input_receipt_SHA256"] == ticket["input_receipt_SHA256"],
                     "Native seven-row continuity or cleanup did not pass")
        report["passed"] = True
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report.update(error_type=type(error).__name__, error_SHA256=base.pin(str(error).encode())["SHA256"])
    report["unknown_GPU_terminal"] = bool(report.get("GPU_attempted") and report["gpu_step"] is None)
    report["replay_permitted"] = False
    base.write(root / "outcome.json", base.wire(report))


def main(mode, path):
    root = Path(path)
    ticket = json.loads(read_result(root / "claim.json"))
    if root != scope_path(ticket["request"]):
        raise ValueError("Wrong owner namespace")
    if mode == "--compute":
        return compute(root, ticket)
    if mode == "--drive":
        drive(root, ticket)
        return 0
    raise ValueError("Unknown owner mode")


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
