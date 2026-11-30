"""Run a full, frozen Gemma TextVQA arm in an already assigned Hygon Slurm step."""

import argparse
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import re
import signal
import socket
import stat
import sys
import time
from types import SimpleNamespace


PROJECT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
ASSETS = PROJECT / "incoming/gemma-textvqa-val5000-hygon-native-assets-v1"
INPUTS = PROJECT / "incoming/gemma-textvqa-val5000-native-input-e03a9c3516e1-v1"
DOMAIN = PROJECT / "results/training-gemma-usgs72-fresh-initial-domain25-v1"
MODEL = PROJECT / "results/training-gemma-original-model-v1/gemma-3-4b-it"
ARMS = ("Hygon", "Hygon_before")
ASSET_PINS = {
    "contract.py": "85268183847c9af8a5a9d444eaf4fe19cd8df19149ffd77d046c3298132752c7",
    "native.py": "b79997039c21ba1a9ce94bbf6ff5ef088aadeaa0bdd7deb425469dbfcf826afb",
    "MODEL_FILES.json": "5c6875cfe190980cad4315703e8d73dbd1fb803d620ea1f707ba35fe5de30c63",
    "STRUCTURAL_BINDING.json": "7bd0b8e46b164ef179ac59a2525322dfb50b6802e3a277c45113a4e9bc6cc8a1",
    "checkpoint-25-files.json": "897b5aadef83c6c4cdab76d2a3d9a24c83e3eb47c6e97a48e7f71e8e24b3515c",
    "receipt.json": "eafe08d3893ed213252f2efa1a8231afaf1fdc0f8a103bde7df64e7e5a2433bf",
}
INPUT_PINS = {
    "identities.json": "c3e42949ca5d35b655995e4991d8f73a12f12f8da7d1428881f1258d3e0b1886",
    "questions.json": "1d247d3e670aebfd02508383239c48d3a97514e2f0dc37712ae7946f18c4387c",
    "media.json": "25d43517b313e1a7d23dcec8107d0c9eb107597b0a471d98aac2f2c600845f3a",
}
VERSIONS = {
    "Pillow": "11.3.0",
    "ms-swift": "4.4.2",
    "tokenizers": "0.22.2",
    "torch": "2.10.0+das.opt1.dtk2604.2606161421.g91a580",
    "transformers": "5.12.1",
}
BRANCH_SECONDS = 4 * 60 * 60


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def pinned(path, expected, limit=2 << 20):
    st = path.lstat()
    need(path.resolve(strict=True) == path and stat.S_ISREG(st.st_mode)
         and 0 < st.st_size <= limit, "invalid declared source file")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    need(len(data) == st.st_size and sha256(data).hexdigest() == expected, "declared source hash differs")
    return data


def verified_inputs():
    assets = {name: pinned(ASSETS / name, digest) for name, digest in ASSET_PINS.items()}
    inputs = {name: pinned(INPUTS / name, digest) for name, digest in INPUT_PINS.items()}
    sys.path.insert(0, str(ASSETS))
    # This isolated worker has no dependency on a different package named contract.
    need("contract" not in sys.modules and "native" not in sys.modules, "frozen modules already shadowed")
    import contract
    import native

    need(Path(contract.__file__) == ASSETS / "contract.py" and Path(native.__file__) == ASSETS / "native.py",
         "unexpected loaded implementation")
    identity = contract.identities(inputs["identities.json"])
    rows = contract.input_plan(identity, contract.document(inputs["questions.json"]),
                               contract.document(inputs["media.json"]))
    need(len(rows) == 5000, "complete ordered workload required")
    report = contract.document(assets["receipt.json"])
    need(report["request"] == "4f048160c481463cb09e7bde543fb58c"
         and report["planned_arms"] == list(ARMS)
         and report["model_members_with_verified_extent"] == 16
         and report["initial_original_link_count"] == 2, "target asset receipt differs")
    return contract, native, assets, inputs, report


def live_grant(grant, arm, now, environment, host):
    request = grant.get("request")
    need(type(request) is str and re.fullmatch("[0-9a-f]{32}", request), "invalid run identity")
    need(grant.get("arm") == arm and grant.get("gold_allowed") is False
         and grant.get("root_single_native_arm") is True
         and grant.get("independent_current_runtime") is True
         and grant.get("vendor") == "HYGON_HIP", "exact approved Hygon arm required")
    start, deadline = grant["authorized_start_epoch"], grant["deadline_epoch"]
    need(type(start) in (float, int) and type(deadline) in (float, int)
         and 0 < start <= now < deadline <= start + BRANCH_SECONDS, "one finite execution window required")
    parent = environment.get("SLURM_JOB_ID")
    step = environment.get("SLURM_STEP_ID", "")
    need(parent in {"1103606", "1194900"} and parent == grant.get("parent")
         and re.fullmatch("[0-9]+", step) and host == grant.get("node")
         and re.fullmatch(r"f[0-9]{2}r[0-9]+n[0-9]{2}", host)
         and host != "f12r2n10", "live Slurm job and project node differ")
    need(re.fullmatch(r"0|[1-9][0-9]*", environment.get("CUDA_VISIBLE_DEVICES", "")),
         "exactly one Slurm DCU selector required")
    return parent + "." + step


def alarm(*_):
    raise TimeoutError("original Gemma Hygon evaluation deadline")


def run(args):
    contract, native, assets, inputs, asset_receipt = verified_inputs()
    if args.verify_inputs:
        print(json.dumps(dict(arms=list(ARMS), planned_each=5000, answer_reads=0,
                              weight_value_reads=0, GPU_calls=0), sort_keys=True))
        return 0

    grant = contract.document(pinned(args.authority, args.authority_sha, 16384))
    host = socket.gethostname().split(".")[0]
    step = live_grant(grant, args.arm, time.time(), os.environ, host)
    runtime = dict(effective_provider_SHA256=asset_receipt["provider_source_SHA256"])
    contract.need(grant["runtime"] == runtime, "granted provider pins differ")
    root = PROJECT / "results" / ("gemma-textvqa-val5000-" + grant["request"])
    need(root.resolve(strict=True) == root and not (root / "generated").exists(),
         "owned empty results root required")
    need({name: metadata.version(name) for name in VERSIONS} == VERSIONS, "effective package versions differ")
    signal.signal(signal.SIGALRM, alarm)
    left = grant["deadline_epoch"] - time.time()
    need(left > 0, "original work window elapsed during runtime precheck")
    # Native preserves the full denominator on cooperative timeout. Give its
    # writer five seconds before the independent hard timeout closes the step.
    signal.setitimer(signal.ITIMER_REAL, left + 5)
    try:
        import torch
        from swift.infer_engine import AdapterRequest, InferRequest, RequestConfig, TransformersEngine
        from swift.model import get_model_processor
        from swift.template import get_template
        from vlm.runtime.first_update_audit import fingerprint

        swift = SimpleNamespace(AdapterRequest=AdapterRequest, InferRequest=InferRequest,
                                RequestConfig=RequestConfig, TransformersEngine=TransformersEngine,
                                get_model_processor=get_model_processor, get_template=get_template)
        source = DOMAIN / "continuous/train/checkpoint-25" if args.arm == "Hygon" else ASSETS / "initial"
        receipt = native.enter_arm(
            args.arm, authority=grant, runtime=runtime,
            identity_raw=inputs["identities.json"], questions_raw=inputs["questions.json"],
            media_raw=inputs["media.json"], media_root=INPUTS / "images", source=source,
            checkpoint_raw=assets["checkpoint-25-files.json"], structural_raw=assets["STRUCTURAL_BINDING.json"],
            model_manifest_raw=assets["MODEL_FILES.json"], model_root=MODEL, output=root / "generated",
            swift=swift, torch=torch, fingerprint=fingerprint,
        )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    with (root / "worker-terminal.json").open("xb") as stream:
        stream.write(contract.packed(dict(request=grant["request"], node=host, step=step,
                                            complete_native_activation=receipt["native_activation"]["activated_requests"] == 5000,
                                            arm_receipt=receipt)))
        stream.flush()
        os.fsync(stream.fileno())
    return 0 if receipt["native_activation"]["activated_requests"] == receipt["planned"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-inputs", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--authority", type=Path)
    parser.add_argument("--authority-sha")
    args = parser.parse_args()
    if args.verify_inputs:
        if args.arm or args.authority or args.authority_sha:
            parser.error("input verification cannot be combined with a model run")
    elif not (args.arm and args.authority and args.authority_sha
              and re.fullmatch("[0-9a-f]{64}", args.authority_sha)):
        parser.error("a model run requires an exact arm and original authority pin")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
