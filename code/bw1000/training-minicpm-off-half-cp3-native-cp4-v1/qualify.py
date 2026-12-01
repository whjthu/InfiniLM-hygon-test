"""Disposable zero-GRES same-image narrow bind and flock qualification."""
import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import time

ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
OLD_RUN = ROOT / "results/training-minicpm-off-order2-cache-60e42ea424e6"
OLD_REQUEST = "60e42ea424e64f73b7f6c14cccffbc54"
OLD_OWNER = "8cd19efb572a2cbed192dc8056697649f6b67cc1d0d74e223ea36eca35776ebf"
DEST = "/public/home/aclsylqidf/.config/miopen"
SOURCE_NAMES = ("miopen_route.py", "cache_route.py", "mount_observation.py", "private_lock.py")


def need(ok, code):
    if not ok:
        raise ValueError(code)


def layout(raw, probe, request, *, root=ROOT, original=OLD_RUN):
    need(len(raw) == 21827 and sha256(raw).hexdigest() == OLD_OWNER, "EXACT_ACTUAL_5637_OWNER")
    matches = [node for node in ast.parse(raw).body
               if isinstance(node, ast.FunctionDef) and node.name == "gpu_command"]
    need(len(matches) == 1, "EXACT_ACTUAL_OWNER_CONTAINER_COMMAND")
    scope = {"Path": type(root), "RESULTS": root/"results", "RUN": original,
             "REQUEST": OLD_REQUEST, "WORKER_CLEANUP": 2080, "shlex": shlex}
    form = ast.Module(body=matches, type_ignores=[])
    exec(compile(form, "<actual generated owner read-only function>", "exec"), scope)
    argv = scope["gpu_command"]({"path": str(original/"worker-config.json"), "SHA256": "0"*64}, 0)
    image = str(root / "containers/dtk26-sandbox-r1")
    cut = argv.index(image)
    need(argv[1:7] == ["exec", "--contain", "--rocm", "--no-home", "--pwd", "/"]
         and argv[cut+1:cut+5] == ["/bin/bash", "--noprofile", "--norc", "-c"], "EXACT_ACTUAL_5637_SHELL_AND_IMAGE")
    original_binds = argv[7:cut]
    need(len(original_binds) % 2 == 0 and all(x == "--bind" for x in original_binds[::2]),
         "EXACT_ACTUAL_5637_BIND_PAIR_LAYOUT")
    bind = {parts[1]: (parts[0], parts[2]) for value in original_binds[1::2] if (parts := value.split(":"))}
    need(len(bind) * 2 == len(original_binds) and {name for name, (_, mode) in bind.items() if mode == "rw"}
         == {"/tmp", "/var/tmp", str(original)}, "EXACT_ORIGINAL_WRITABLE_BIND_SET")
    need(bind["/tmp"] == (str(original/"native-scratch/tmp"), "rw")
         and bind["/var/tmp"] == (str(original/"native-scratch/var-tmp"), "rw")
         and all(bind[str(original / path)] == (str(original/path), "ro") for path in ("view", "src", "framework"))
         and DEST not in bind, "EXACT_OLD_LAYOUT_NO_MIOPEN_SUBTREE")
    bind[str(original)] = (str(original), "ro")
    bind["/tmp"] = (str(probe / "native-scratch/tmp"), "rw")
    bind["/var/tmp"] = (str(probe / "native-scratch/var-tmp"), "rw")
    bind[DEST] = (str(probe / "native-scratch/miopen"), "rw")
    bind[str(probe)] = (str(probe), "rw")
    bind[str(probe/"src")] = (str(probe/"src"), "ro")
    marker = "python3 -I -S -B " + shlex.quote(str(original/"src/cache_route.py"))
    prefix, separator, _ = argv[-1].partition(marker)
    need(separator and prefix.startswith("set -euo pipefail; ulimit -c 0; source /opt/dtk/env.sh; "),
         "EXACT_PREEXISTING_CACHE_EXPORT_SHELL")
    shell = prefix + "export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1; "
    shell += "exec " + shlex.join(["python3", "-I", "-S", "-B", str(probe/"src/miopen_route.py"),
                                  "probe", str(probe), request, str(original/"view/training800.jsonl")])
    rendered = [argv[0], "exec", "--contain", "--no-home", "--pwd", "/"]
    for target, (source, mode) in bind.items():
        rendered.extend(["--bind", f"{source}:{target}:{mode}"])
    return rendered + [image, "/bin/bash", "--noprofile", "--norc", "-c", shell]


def put(path, raw):
    with path.open("xb") as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--request", required=True)
    p.add_argument("--manifest-sha", required=True)
    args = p.parse_args()
    request = args.request
    step = os.environ.get("SLURM_STEP_ID", "")
    need(re.fullmatch(r"[a-f0-9]{32}", request) and request != OLD_REQUEST
         and os.getuid() == 154459 and socket.gethostname().split(".")[0] == "f13r1n19"
         and os.environ.get("SLURM_JOB_ID") == "1103606" and re.fullmatch(r"\d+", step)
         and os.environ.get("SLURM_STEP_GPUS") in (None, "", "(null)")
         and os.environ.get("SLURM_GPUS_ON_NODE") in (None, "", "0"), "ACTUAL_N19_ZERO_GRES")
    need(any(f"/job_1103606/step_{step}/" in row + "/" for row in Path("/proc/self/cgroup").read_text().splitlines()),
         "ACTUAL_N19_NUMBERED_CGROUP")
    here = Path(__file__).resolve().parent
    manifest = (here / "SOURCE_FILES.json").read_bytes()
    need(sha256(manifest).hexdigest() == args.manifest_sha, "EXACT_REVIEWED_SCOPE_SOURCE_MANIFEST")
    pins = json.loads(manifest)["files"]
    pieces = {name: (here / name).read_bytes() for name in SOURCE_NAMES}
    for name, raw in pieces.items():
        need(pins[name] == {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}, "EXACT_REVIEWED_PROBE_MEMBER")
    probe = ROOT / "incoming" / ("miopen-off-order2-zero-gres-" + request)
    owner = (OLD_RUN / "owner.py").read_bytes()
    argv = layout(owner, probe, request)
    parent = probe.parent
    need(parent.resolve(strict=True) == parent and parent.is_dir(), "EXACT_PRIVATE_SCOPE_PARENT")
    probe.mkdir(mode=0o700)
    put(probe/"intent.json", (json.dumps(dict(request=request, prior_owner_SHA256=OLD_OWNER,
        argv_SHA256=sha256(json.dumps(argv).encode()).hexdigest(), step="1103606."+step), sort_keys=True)+"\n").encode())
    for path in ("src", "native-scratch", "native-scratch/tmp", "native-scratch/var-tmp",
                 "native-scratch/miopen", "native-scratch/miopen/miopen-lockfiles"):
        (probe / path).mkdir(mode=0o700)
    for name, raw in pieces.items():
        put(probe / "src" / name, raw)
    report = dict(request=request, stage="MODEL_FREE_NARROW_MIOPEN_CONFIG_FLOCK", original_GPU=0,
                  step="1103606."+step, started_epoch=time.time(), passed=False)
    try:
        with (probe/"stdout.log").open("xb") as out, (probe/"stderr.log").open("xb") as err:
            child = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=err, cwd="/",
                                   timeout=65, check=False)
        report["container_returncode"] = child.returncode
        guest = probe/"miopen-zero-gres-qualification.json"
        if guest.is_file():
            data = guest.read_bytes()
            report["guest"] = json.loads(data)
            report["guest_SHA256"] = sha256(data).hexdigest()
        report["passed"] = child.returncode == 0 and report.get("guest", {}).get("passed") is True
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        report["failure"] = {"type": type(exc).__name__, "message_SHA256": sha256(str(exc).encode()).hexdigest()}
    raw = (json.dumps(report, sort_keys=True)+"\n").encode()
    put(probe/"result.json", raw)
    print(raw.decode(), end="", flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
