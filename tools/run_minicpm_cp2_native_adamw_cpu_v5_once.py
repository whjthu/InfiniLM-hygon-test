"""Stage exact MiniCPM diagnostic sources and run one contained zero-GRES step."""
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time


ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
RESULTS = ROOT / "results"
PARENT, NODE = "1103606", "f13r1n19"
CONTAINER = ROOT / "containers/dtk26-sandbox-r1"
APPTAINER = "/public/software/apps/apptainer/1.3.4/bin/apptainer"
MANIFEST = "eb4f77f1f570d82532d3497bf6e07b5e7d2e735017b2f60fe98aec455f6c7ca3"
RESULT_MOUNTS = (
    "training-minicpm-off-native2-c6dab1cb2089",
    "training-minicpm-off-native-cp3-639a2bd908bc",
    "training-minicpm-off-native6-cpu-1fde0c1744ce",
    "minicpm-cp2-adamw-identity-4913a38df321451b85d8d4b5afa24a99",
)
RUNTIME_MOUNTS = {
    "training-vlm-swift-offline-runtime-v1": "/swift-runtime",
    "training-minicpm-hygon-processor-r2/cpu/runtime-site": "/minicpm-transformers",
    "training-qwen-vision014-CPU-v2/vision": "/vision",
    "training-vlm-swift-public-artifacts-v1/packages": "/wheels/swift",
    "training-minicpm-hygon-processor-r2/packages": "/wheels/transformers",
}
COLUMNS = "JobIDRaw,JobName%120,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End"
ENV = {**os.environ, "LC_ALL": "C", "TZ": "UTC", "SLURM_TIME_FORMAT": "standard"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def query(*args):
    for delay in (0, 0.3, 0.75):
        if delay:
            time.sleep(delay)
        result = subprocess.run(args, env=ENV, capture_output=True, text=True, timeout=12, check=True)
        if not result.stderr and len(result.stdout) < 2 << 20:
            return result.stdout.splitlines()
    raise RuntimeError("Unclean bounded scheduler query")


def as_data(payload):
    raw = {n: base64.b64decode(v, validate=True) for n, v in payload.items()}
    mf = raw.pop("SOURCE_FILES.json")
    require(sha256(mf).hexdigest() == MANIFEST, "Rendered manifest differs")
    pins = json.loads(mf)
    require(set(pins) == set(raw) and len(raw) == 7, "Source membership differs")
    for name, content in raw.items():
        require(re.fullmatch(r"[a-z_]+\.py", name) and len(content) == pins[name]["bytes"]
                and sha256(content).hexdigest() == pins[name]["SHA256"], "Rendered source bytes differ")
    return {**raw, "SOURCE_FILES.json": mf}


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def worker(payload, request):
    scope = payload["scope"]
    require(re.fullmatch(r"[a-f0-9]{32}", scope) is not None, "Invalid fixed scope")
    require(not any(os.environ.get(k) for k in ("SLURM_OVERLAP", "SRUN_OVERLAP")), "Inherited overlap")
    check = as_data(payload["files"])
    started = time.time()
    deadline = started + 240
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(started - 86400))
    label = "minicpm-cp2-adamw-identity-v5-" + scope[:12]
    stage = ROOT / "incoming" / ("minicpm-cp2-adamw-identity-v5-" + scope)
    guest_output = RESULTS / ("minicpm-cp2-adamw-identity-v5-" + scope)

    def accounting():
        return [q for s in query("sacct", "-nP", "-S", since, "-j", PARENT, "-o", COLUMNS)
                if len(q := s.split("|")) == 9 and q[1] == label]

    job, = query("scontrol", "show", "job", PARENT, "--oneliner")
    info = dict(s.split("=", 1) for s in job.split() if "=" in s)
    nodes = query("scontrol", "show", "hostnames", info["NodeList"])
    require(info["JobState"] == "RUNNING" and info["UserId"].endswith(f"({os.getuid()})")
            and "gres/dcu=320" in info["AllocTRES"].split(",") and len(set(nodes)) == len(nodes) == 40
            and NODE in nodes, "Wrong owned parent")
    require(not os.path.lexists(stage) and not os.path.lexists(guest_output) and not accounting(),
            "Original namespace or label exists")
    fixed = {RESULTS / n: str(RESULTS / n) for n in RESULT_MOUNTS}
    fixed.update({RESULTS / p: target for p, target in RUNTIME_MOUNTS.items()})
    require(CONTAINER.is_dir() and all(src.is_dir() for src in fixed), "Frozen mount source is missing")
    stage.mkdir(mode=0o700)
    source = stage / "source"
    view = stage / "results-view"
    source.mkdir()
    view.mkdir()
    for n in RESULT_MOUNTS:
        (view / n).mkdir()
    for name, content in check.items():
        with (source / name).open("xb") as stream:
            stream.write(content)
    save(stage / "intent.json", dict(transport_request=request, scope=scope, parent=PARENT, node=NODE,
                                    label=label, epoch=started, deadline=deadline, manifest=MANIFEST,
                                    CPUs=4, GPU=0, memory_MiB=16384))
    binds = [f"{source}:/approved/source:ro", f"{view}:{RESULTS}:rw", "/opt/hyhal:/opt/hyhal:ro"]
    binds += [f"{src}:{dest}:ro" for src, dest in fixed.items()]
    command = ["srun", f"--jobid={PARENT}", f"--job-name={label}", "--exact", "--immediate=5",
               "--nodes=1", "--ntasks=1", f"--nodelist={NODE}", "--cpus-per-task=4",
               "--mem=16384M", "--gres=none", "--time=00:04:00", "--kill-on-bad-exit=1",
               APPTAINER, "exec", "--contain", "--no-home", "--pwd", "/"]
    for mount in binds:
        command += ["--bind", mount]
    script = (
        "set -euo pipefail; ulimit -c 0; source /opt/dtk/env.sh; "
        "export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
        "OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 "
        "ROCR_VISIBLE_DEVICES=-1 PYTHONPATH=/vision:/minicpm-transformers:/swift-runtime/site; "
        "LEFT=$(python3 -B -c " + shlex.quote(f"import time;print(int({deadline!r}-time.time())-12)")
        + '); test "$LEFT" -gt 180; exec /usr/bin/timeout --kill-after=5s "$LEFT" '
        f"python3 -B /approved/source/probe.py --request {scope} --node {NODE} "
        f"--parent {PARENT} --manifest-sha {MANIFEST}"
    )
    command += [str(CONTAINER), "/bin/bash", "--noprofile", "--norc", "-c", script]
    with (stage / "CPU.log").open("xb") as log:
        try:
            rc = subprocess.run(command, env=ENV, stdout=log, stderr=subprocess.STDOUT,
                                timeout=max(1, deadline-time.time())).returncode
        except subprocess.TimeoutExpired:
            rc = None
    rows = []
    for _ in range(12):
        rows = accounting()
        if len(rows) == 1 and rows[0][2].split()[0] not in {"RUNNING", "PENDING", "COMPLETING"}:
            break
        time.sleep(0.6)
    matched = (len(rows) == 1 and re.fullmatch(PARENT + r"\.\d+", rows[0][0]) is not None
               and rows[0][5:7] == [NODE, "cpu=4,mem=16G,node=1"])
    output = view / guest_output.name
    pins = {}
    for name in ("result.json", "native-training-activation.json", "saved-optimizer-projection.json"):
        path = output / name
        if path.is_file():
            with path.open("rb") as stream:
                content = stream.read(65537)
            require(len(content) <= 65536, "Original result exceeds bounded projection")
            pins[name] = dict(bytes=len(content), SHA256=sha256(content).hexdigest())
    report = dict(request=request, scope=scope, returncode=rc, resource_match=matched, accounting=rows,
                  file_pins=pins, log_bytes=(stage / "CPU.log").stat().st_size, model_forwards=0, optimizer_steps=0)
    save(stage / "outcome.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(dict(request=REQUEST, rc=0, outcome=worker(json.load(sys.stdin), REQUEST)),
                     sort_keys=True), flush=True)
