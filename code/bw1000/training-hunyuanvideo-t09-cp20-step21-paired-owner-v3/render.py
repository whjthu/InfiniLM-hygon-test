"""Render the paired HunyuanVideo owner with the observed login NFS mount."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

from mount_custody import require, verify_pair


HERE = Path(__file__).resolve().parent
BASE = HERE.with_name("training-hunyuanvideo-t09-cp20-step21-paired-owner-v2")
BASE_RENDER_SHA = "6885e69aeaf42b81bf8faa08f627fce39c74ccde2dee7cf3d8fcadca19cdf4bd"
CUSTODY_SHA = "e6dd6110a702f9a7b5e43d1d755ce7ac6d02b3115ccc1814318eab979f8f761c"
ACCOUNTING_SHA = "20987ab348d079ac67ed9a74acb70d28a72fecdca507dc144e04f4432fea06b1"
RETIRED_REQUEST = "01dfca6e9b704e6b82cd1b5011ac367f"


def evidence(path, pin):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "EXACT_T09_CUSTODY_RECEIPT_BYTES")
    value = json.loads(raw)
    require(value["remote_outcome"] == "RESPONSE_OBSERVED"
            and value["remote_received"] is value["authority_verified"] is True,
            "AUTHENTICATED_T09_CUSTODY_RECEIPT")
    return value["response"]


def binding(custody, terminal):
    current = evidence(custody, CUSTODY_SHA)
    account = evidence(terminal, ACCOUNTING_SHA)
    require(current["srun_rc"] == 0 and current["actual_GPU_steps"] == 0
            and current["compute"]["step"] == "1103606.6306"
            and account["exact_6306_terminal"] == [
                "1103606.6306|t09-cp21-custody-c2d43e8d66b1|COMPLETED|0:0|0|f13r3n13|cpu=1,mem=1G,node=1"]
            and not any(account["marker_presence"].values())
            and account["old_scope_accounting"] == [
                "1103606.6305|t09-cp21-live-route-01dfca6e9b70|COMPLETED|0:0|0|f13r3n13|cpu=1,mem=1G,node=1"],
            "T09_NFS_CUSTODY_C0_AND_RETIRED_SOURCE_ONLY_SCOPE")
    host, compute = current["host"], current["compute"]["projection"]
    verify_pair(host, compute)
    return dict(host=host, compute=compute, custody_receipt_SHA256=CUSTODY_SHA,
                terminal_receipt_SHA256=ACCOUNTING_SHA, zero_GRES_step=current["compute"]["step"])


def render(request, cp20, custody, terminal, claim=None):
    require(request != RETIRED_REQUEST and sha256((BASE / "render.py").read_bytes()).hexdigest() == BASE_RENDER_SHA,
            "FRESH_T09_SCOPE_AND_EXACT_V2_RENDERER")
    v2 = runpy.run_path(str(BASE / "render.py"))
    proof = binding(custody, terminal)
    files = v2["render"](request, cp20, claim)
    manifest = json.loads(files.pop("SOURCE_FILES.json"))
    placement = json.loads(files["PLACEMENT.json"])
    placement.update(host_model_dev=54, host_model_observed_devs=[54])
    files["PLACEMENT.json"] = v2["wire"](placement)
    for name in ("placement.py", "contract.py"):
        source = files[name].decode()
        source = v2["swap"](source, 'PLACEMENT["host_model_observed_devs"]==[47,53]', 'PLACEMENT["host_model_observed_devs"]==[54]')
        source = v2["swap"](source, 'in (47,53)', '==54')
        if name == "contract.py":
            source = v2["swap"](source, '    model = p["model"]\n    current_identity = validate_model_observation',
                                '    if not execution_mount:\n        from mount_custody import verify_current_host\n'
                                '        verify_current_host(WEIGHT)\n    model = p["model"]\n'
                                '    current_identity = validate_model_observation')
        files[name] = source.encode()
    files["mount_custody.py"] = (HERE / "mount_custody.py").read_bytes()
    files["NFS_CUSTODY.json"] = v2["wire"](proof)
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    manifest["files"] = {name: v2["pin"](raw) for name, raw in files.items()}
    manifest["host_custody_receipt_SHA256"] = CUSTODY_SHA
    manifest["host_custody_accounting_SHA256"] = ACCOUNTING_SHA
    return {**files, "SOURCE_FILES.json": v2["wire"](manifest)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    for arg in ("cp20", "custody", "terminal", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--claim", type=Path)
    args = parser.parse_args()
    files = render(args.request, args.cp20, args.custody, args.terminal,
                   args.claim.read_bytes() if args.claim else None)
    args.out.mkdir(mode=0o700)
    for name, raw in files.items():
        with (args.out / name).open("xb") as stream:
            stream.write(raw)
    print(json.dumps(dict(members=len(files)-1, manifest_SHA256=sha256(files["SOURCE_FILES.json"]).hexdigest())))


if __name__ == "__main__":
    main()
