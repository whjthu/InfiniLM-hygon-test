"""Package deterministic source-only fixtures for the exact CP3 target stage."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OFF = "code/bw1000/training-minicpm-off-native-two-updates-v1/"
OLD = "code/bw1000/training-minicpm-usgs-exposure25-resume20-target-v2/"
DEPS = {
    "order.py": ("code/bw1000/training-minicpm-off-cp2-resume3-order-proof-v3/probe.py",
                 "d3ae5c9ce3fefcb81079003d7e0919cfce80d81ced5d4beb46d086cf0abbf74d"),
    "render_worker.py": (OFF+"render_worker.py", "b9696fb49cb22129a841fb528256d5467966b6f9ed8d181dc391f475cd30c891"),
    "render_owner.py": (OFF+"render_owner.py", "517c3dfc7ddc9371f8c5216b8b586848c1e11e775d6ba7456b5779e7916fa105"),
    "scope_contract.py": (OFF+"scope_contract.py", "d0278a49b302b984a4a755d45f7f04c013adcaf1e83de2823440631366bf3f06"),
    "base-worker.py": (OLD+"worker.py", "6c9437969121b53e735611131fbd05e9dbb1b4bf18d4714002bb6e7d121b2348"),
    "base-owner.py": ("tools/control_minicpm_usgs_pair_target_v3.py", "11e6629bd3c4d1e8e3158ef2a188b80f296178a6bf63abe9169191cc9a875ba3"),
    "snapshot.py": (OLD+"snapshot.py", "be40cbf5d125be73362cab83c718169a974f8f3d9f02c977f65fc97ea0088134"),
    "owned_processes.py": (OLD+"owned_processes.py", "6c99392ee4210e23fa4e9e5a6be4290ca2c12fa9d0dd3e4c7b40d415977950c7"),
    "read_training_slurm_membership.py": ("tools/read_training_slurm_membership.py", "9b3b0ca57c7ade5c28874faf46aa6925178ec0536f666842a085a76825d06de7"),
    "slurm_accounting.py": ("code/bw1000/training-qwen-native25-hip-v3/slurm_accounting.py",
                           "15a42839fd887a52e415104dcef2a4a548480be5da380f8cbd6980ddb55d3c0b"),
    "prepare_minicpm_usgs_pair_target_v3.py": ("tools/prepare_minicpm_usgs_pair_target_v3.py",
                                             "0193860f93482ce22ef23a9193740ef9fb603389e2e1b4f5cd598a3c735109bc"),
}
NEW = ("stage.py", "contract.py", "cp3_run.py", "cp3_callback.py", "reload_cp3.py", "render.py")


def contents():
    files = {}
    for name, (path, pin) in DEPS.items():
        raw = (REPO / path).read_bytes().replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != pin:
            raise ValueError("Original helper bytes differ: " + name)
        files[name] = raw
    for name in NEW:
        files[name] = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
    for name, raw in files.items():
        compile(raw, name, "exec")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = contents()
    raw = (json.dumps({n: {"SHA256": sha256(b).hexdigest(), "bytes": len(b)} for n, b in files.items()},
                      sort_keys=True) + "\n").encode()
    args.output.mkdir(mode=0o700)
    for name, body in {**files, "BUNDLE.json": raw}.items():
        with (args.output / name).open("xb") as out:
            out.write(body)
    print(sha256(raw).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
