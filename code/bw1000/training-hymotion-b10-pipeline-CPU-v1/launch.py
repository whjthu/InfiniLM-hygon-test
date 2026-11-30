"""Stage the original HY Motion sources and run a zero-card pipeline qualification once."""
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from zipfile import ZipFile


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
RESULTS = ROOT / "results"
QUALIFIED = RESULTS / "training-hymotion-target-meta-CPU-v2/source"
GEOMETRY = RESULTS / "hymotion-wooden-native-cpu-fefb78971780/source/assets"
DATA = RESULTS / "hymotion-dual-cache-native-307a9a4ecb01/evidence/train-cache"
WEIGHTS = ROOT / "candidates/training-hymotion-official-base-v1"
CLIP = ROOT / "candidates/training-hymotion-clip-text-only-32bd642-v1"
QWEN_ALIAS = Path("/public/home/aclsylqidf/shared/Qwen3-8B")
QWEN = QWEN_ALIAS.parent / ".infinifabric-models-20261027-fef304a05440/Qwen3-8B--b968826d9c46dd6066d109eabc6255188de91218"
HYHAL = Path("/usr/local/hyhal")
NODE, PARENT = "f13r1n14", "1103606"
SPEC = "6b4d8a42486c7c4eb38a9addaa58bcf57377b735acf2fda2a704c85c65a1ef58"
COLUMNS = "JobIDRaw,JobName%100,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End"
WHEEL_SHA = "aa1db4bed13bd04952f28a53cdf4336d1ab60417c1d9698d7a239fec1cf2bcf8"


def require(ok, code):
    if not ok:
        raise ValueError(code)


def wire(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def once(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def checked(path, sha, size=None):
    require(path.is_file() and path.resolve(strict=True) == path and path.stat().st_size <= 1 << 20,
            "EXACT_SMALL_CANONICAL_ASSEMBLY_MEMBER")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == sha and (size is None or len(raw) == size), "PINNED_ASSEMBLY_SHA")
    return raw


def query(*args):
    return subprocess.check_output(args, text=True, timeout=8, env=dict(os.environ, TZ="UTC", LC_ALL="C"))


def authority(label):
    job = dict(part.split("=", 1) for part in query("scontrol", "show", "job", PARENT, "--oneliner").split() if "=" in part)
    require(job.get("JobId") == PARENT and job.get("JobState") == "RUNNING" and job.get("UserId", "").endswith("(154459)")
            and NODE in query("scontrol", "show", "hostnames", job["NodeList"]).splitlines(), "EXACT_CURRENT_PARENT_NODE")
    rows = query("sacct", "-nP", "-j", PARENT, "-S", "now-1day", "-o", COLUMNS)
    active = query("squeue", "--steps", "-h", "-j", PARENT, "-o", "%i|%j")
    require(not any(row.split("|")[1:2] == [label] for row in rows.splitlines())
            and not any(row.rsplit("|", 1)[-1] == label for row in active.splitlines()), "NO_REPLAY_OF_EXACT_LABEL")


def stage_wheel(root, raw):
    require(0 < len(raw) < 64 << 10 and sha256(raw).hexdigest() == WHEEL_SHA, "EXACT_PUBLISHER_WHEEL")
    with ZipFile(BytesIO(raw)) as wheel:
        members = wheel.infolist()
        require(len(members) == len({x.filename for x in members}) and 0 < len(members) <= 80
                and 0 < sum(x.file_size for x in members) < 1 << 20
                and all(re.fullmatch(r"(?:torchdiffeq|torchdiffeq-0\.2\.5\.dist-info)/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", x.filename)
                        and not any(v in (".", "..") for v in x.filename.split("/"))
                        and not x.is_dir() and (x.external_attr >> 16) & 0o170000 in (0, 0o100000)
                        for x in members), "EXACT_PURE_PYTHON_WHEEL_MEMBERS")
        root.mkdir(mode=0o700)
        for member in members:
            destination = root / member.filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            once(destination, wheel.read(member))
    return len(members)


def launch(request, packet):
    require(os.getuid() == 154459 and re.fullmatch("[a-f0-9]{32}", request)
            and re.fullmatch("[a-f0-9]{40}", packet["publication"]), "EXACT_BOUND_HOST_CALL")
    label = "hymotion-b10-pipe-cpu-" + request[:12]
    authority(label)
    require(QWEN_ALIAS.resolve(strict=True) == QWEN and Path("/opt/hyhal").resolve(strict=True) == HYHAL,
            "EXACT_QUALIFIED_SHARED_ALIASES")
    checked(QWEN / "config.json", "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30", 728)
    pins = packet["pins"]
    require(set(pins) == {"probe.py", "worker.py", "sealed_pipeline.py", "ASSETS.json"}
            and set(packet["files"]) == set(pins), "EXACT_FOUR_PACKAGE_FILES")
    files = {name: b64decode(value, validate=True) for name, value in packet["files"].items()}
    require(all(0 < len(raw) <= 32768 and sha256(raw).hexdigest() == pins[name] for name, raw in files.items()),
            "EXACT_PACKAGED_FILE_SHA")
    assets = json.loads(files["ASSETS.json"])
    spec = json.loads(checked(QUALIFIED / "META_SPEC.json", SPEC, 36790))
    source_dir = RESULTS / (label + "-" + request)
    resuming = packet.get("continue_pre_intent") is True
    dependency = packet.get("torchdiffeq_wheel")
    require(dependency is None or not resuming, "NEW_SCOPE_FOR_DEPENDENCY_VARIANT")
    if resuming:
        require(source_dir.resolve(strict=True) == source_dir and source_dir.stat().st_uid == os.getuid()
                and {p.name for p in source_dir.iterdir()} == {"bundle", "upstream", "output"}
                and not any((source_dir / "output").iterdir()), "EXACT_COMPLETE_PRE_INTENT_STAGE")
    else:
        source_dir.mkdir(mode=0o700)
        for name in ("bundle", "upstream", "output"):
            (source_dir / name).mkdir(mode=0o700)

    def stage(path, raw):
        if resuming:
            checked(path, sha256(raw).hexdigest(), len(raw))
        else:
            once(path, raw)

    for name, raw in files.items():
        stage(source_dir / "bundle" / name, raw)
    for name, pin in spec["upstream_files"].items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "EXACT_UPSTREAM_RELATIVE_PATH")
        dest = source_dir / "upstream" / name
        if not resuming:
            dest.parent.mkdir(parents=True, exist_ok=True)
        stage(dest, checked(QUALIFIED / "upstream" / name, pin["SHA256"], pin["bytes"]))
    for name, pin in assets.items():
        require(re.fullmatch(r"(?:stats/(?:Mean|Std)\.npy|scripts/gradio/static/assets/dump_wooden/[A-Za-z_]+\.(?:bin|json))", name),
                "EXACT_PUBLISHER_ASSET_RELATIVE_PATH")
        dest = source_dir / "upstream" / name
        if not resuming:
            dest.parent.mkdir(parents=True, exist_ok=True)
        stage(dest, checked(GEOMETRY / Path(name).name, pin["SHA256"], pin["bytes"]))
    wheel_members = 0
    if dependency is not None:
        wheel_members = stage_wheel(source_dir / "python-dependencies", b64decode(dependency, validate=True))
    argv = ["srun", "--threads=1", "--jobid=" + PARENT, "--job-name=" + label, "--exact", "--immediate=5",
            "--chdir=/", "-N1", "-n1", "--nodelist=" + NODE, "--cpus-per-task=4", "--mem=20480M", "--gres=none",
            "--time=00:04:00", "--kill-on-bad-exit=1", "/public/software/apps/apptainer/1.3.4/bin/apptainer",
            "exec", "--contain", "--no-home", "--pwd", "/"]
    binds = ((source_dir / "bundle", "/bundle", "ro"), (source_dir / "upstream", "/hymotion-src", "ro"),
             (source_dir / "output", "/output", "rw"), (QUALIFIED, "/qualified", "ro"),
             (DATA, "/data", "ro"), (WEIGHTS, "/weights", "ro"), (QWEN, "/qwen", "ro"), (CLIP, "/clip", "ro"),
             (RESULTS / "training-t06-sdxl-runtime-v1", "/training-runtime", "ro"), (HYHAL, "/opt/hyhal", "ro"))
    for path, dest, mode in binds:
        require(path.is_dir() and path.resolve(strict=True) == path, "EXACT_SOURCE_BOUND_DIRECTORY")
        argv.extend(("--bind", f"{path}:{dest}:{mode}"))
    if dependency is not None:
        extra = source_dir / "python-dependencies"
        argv.extend(("--bind", f"{extra}:/project-dependencies:ro"))
    shell = """set -euo pipefail
umask 077
ulimit -c 0
source /opt/dtk/env.sh
export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/training-runtime/site
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HY_ASSET_MANIFEST_SHA256="$2"
exec /usr/bin/python3 -B -u /bundle/probe.py "$1"
"""
    if dependency is not None:
        shell = shell.replace("PYTHONPATH=/training-runtime/site", "PYTHONPATH=/project-dependencies:/training-runtime/site")
        shell = shell.replace('export HY_ASSET_MANIFEST_SHA256="$2"', 'export HY_ASSET_MANIFEST_SHA256="$2" HY_EXPECT_TORCHDIFFEQ=0.2.5')
    argv.extend((str(ROOT / "containers/dtk26-sandbox-r1"), "/bin/bash", "--noprofile", "--norc", "-c",
                 shell, "hymotion-b10-pipe-cpu", request, pins["ASSETS.json"]))
    authority(label)
    once(source_dir / "intent.json", wire(dict(request=request, label=label, publication=packet["publication"],
         CPU=4, GPU=0, mem_MiB=20480, slurm_seconds=240, epoch=time.time(),
         argv_SHA256=sha256(wire(argv)).hexdigest(), prepared_asset_files=len(assets), pins=pins, resumed_pre_intent=resuming,
         wheel_member_count=wheel_members, torchdiffeq_SHA256=WHEEL_SHA if dependency is not None else None)))
    result = subprocess.run(argv, capture_output=True, timeout=250)
    once(source_dir / "stdout.private", result.stdout)
    once(source_dir / "stderr.private", result.stderr)
    worker = None
    try:
        candidate = json.loads(result.stdout.decode().splitlines()[-1])
        require(candidate["request"] == request, "EXACT_WORKER_RESULT")
        worker = candidate
    except (UnicodeError, ValueError, IndexError, KeyError):
        pass
    out = dict(request=request, label=label, directory=source_dir.name, rc=result.returncode, worker=worker,
               stderr_SHA256=sha256(result.stderr).hexdigest(), stdout_SHA256=sha256(result.stdout).hexdigest())
    once(source_dir / "result.json", wire(out))
    return out


if __name__ == "__main__":
    os.umask(0o077)
    packet = json.load(sys.stdin)
    scope = packet.get("prior_scope", REQUEST)
    require(scope == REQUEST or packet.get("continue_pre_intent") is True, "EXACT_CONTINUATION_SCOPE")
    try:
        print(json.dumps(launch(scope, packet), sort_keys=True), flush=True)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        category = str(error)
        print(json.dumps(dict(request=scope, control_request=REQUEST, error=type(error).__name__,
                              reason=category if re.fullmatch("[A-Z0-9_]+", category) else None),
                         sort_keys=True), flush=True)
