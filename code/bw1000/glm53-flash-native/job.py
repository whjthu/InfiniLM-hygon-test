"""Build and verify the native Flash HIP components in a disposable DTK container."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


def write(path, obj):
    data = (json.dumps(obj, indent=2) + "\n").encode()
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)
    return hashlib.sha256(data).hexdigest()


def run(bundle, expected, request_file):
    request = json.loads(request_file.read_bytes())
    output = request_file.parent
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != expected:
        raise ValueError("Flash code bundle failed SHA-256 verification")
    root = Path.home() / "hygon-inference-refactor-20261014"
    model = root / "models/glm53-flash-bf16-f9fed3bb-v1/model"
    container = root / "containers/dtk26-sandbox-r1"
    include = root / "src/InfiniLM/third_party/json/single_include"
    with tempfile.TemporaryDirectory(prefix="glm53-flash-native-", dir="/tmp") as folder:
        scratch = Path(folder)
        with zipfile.ZipFile(bundle) as archive:
            for name in archive.namelist():
                if Path(name).name != name or not name.endswith((".hpp", ".h", ".cpp")):
                    raise ValueError(f"Unexpected source member: {name}")
                (scratch / name).write_bytes(archive.read(name))
        shell = """
set -eo pipefail
source /opt/dtk/env.sh
cd /tmp
g++ -std=c++17 -O2 -I "$1" flash_checkpoint.cpp checkpoint_probe.cpp -lstdc++fs -o checkpoint_probe
./checkpoint_probe "$2" 16 > "$3/checkpoint.log"
hipcc -std=c++17 -O2 --offload-arch=gfx936 flash_hip.cpp flash_dsa_hip.cpp component_probe.cpp -o component_probe
ldd ./component_probe > "$3/linkage.log"
for device in 0 1 2 3 4 5 6 7; do ./component_probe "$device"; done
"""
        cmd = ["/public/software/apps/apptainer/1.3.4/bin/apptainer", "exec", "--rocm", "--contain", "--no-home",
               "--bind", f"{root}:{root}:ro", "--bind", f"{scratch}:/tmp",
               "--bind", f"{output}:{output}:rw", "--bind", "/opt/hyhal:/opt/hyhal:ro", str(container),
               "bash", "-c", shell, "flash-native", str(include), str(model), str(output)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=340)
            code, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            code = 124
            stdout = (exc.stdout or b"").decode(errors="replace")
            stderr = (exc.stderr or b"").decode(errors="replace")
        (output / "stdout.log").write_text(stdout)
        (output / "stderr.log").write_text(stderr)
    checksum = write(output / "report.json", {
        "passed": code == 0, "returncode": code, "source_sha256": expected,
        "logs": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(output.glob("*.log"))},
        "scope": "C++ checkpoint header validation and native HIP mHC/KDA/NoPE DSA components"
    })
    store = Path(request["object_root"]) / checksum
    if not store.exists():
        shutil.copyfile(output / "report.json", store.with_suffix(".tmp"))
        store.with_suffix(".tmp").replace(store)
    write(output / "receipt.json", {
        "schema_version": 1, "attempt_id": request["attempt_id"], "stage": "check",
        "outcome": "succeeded" if code == 0 else "failed",
        "artifacts": [{"id": "verification-report", "version": "v1", "sha256": checksum}],
        "conclusion": f"Flash native checkpoint/mHC/KDA return code {code}"
    })
    raise SystemExit(code)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
