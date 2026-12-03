"""Run the existing resumable downloader against the verified official ModelScope view."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import ssl
import subprocess
import sys
from urllib.parse import urlsplit
from urllib.request import HTTPSHandler, Request, build_opener


SOURCE = "https://modelscope.cn/models/ZhipuAI/GLM-5.3-BF16/resolve/master"
ALLOWED = {"modelscope.cn", "cdn-lfs-cn-1.modelscope.cn"}
CA = Path("/etc/pki/tls/certs/ca-bundle.crt")
CA_SHA256 = "a0a9885edfce047620854ee7bb4214dfc2a19d666b7fc2c9def6f439c69e7739"
HF_MANIFEST_SHA256 = "e80857877b84bf21e90678fc0369dea39959c6f615c55a58359db4746fc073c4"
EQUIVALENCE_SHA256 = "c5b5d9256dbb50d3cc43f5a9a4229c7f0c98871b857aa7b8121aa333f55fd0d6"


def pin(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Frozen dependency changed: {path.name}")
    return raw


def publish(path, value):
    raw = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return sha256(raw).hexdigest()


def verify_route(controls, parent, node, failed_compute_step):
    if failed_compute_step is None:
        if (os.environ.get("SLURM_JOB_ID") != parent or os.environ.get("SLURMD_NODENAME") != node
                or os.environ.get("SLURM_STEP_GPUS") not in (None, "", "(null)")):
            raise ValueError("Expected the owned zero-device Slurm step")
        return {"scheduler_step": parent + "." + os.environ["SLURM_STEP_ID"]}
    if os.environ.get("SLURM_STEP_ID") or not failed_compute_step.startswith(parent + "."):
        raise ValueError("A validated compute-step failure is required for login ingress")
    rows = subprocess.check_output(["sacct", "-nP", "-j", failed_compute_step, "--duplicates",
                                   "-o", "JobIDRaw,State,ExitCode"], text=True, timeout=8).splitlines()
    if ([s for s in rows if s.startswith(failed_compute_step + "|")] != [failed_compute_step + "|FAILED|1:0"]
            or "Name or service not known" not in (controls / "download.stderr").read_text(encoding="utf8")):
        raise ValueError("The original exact step has not confirmed pre-download DNS failure")
    if (controls / "downloader-intent-v1.json").exists():
        raise ValueError("An original downloader may already have handled this scope")
    return {"scheduler_step": None, "route": "existing_scnet_login_ingress", "prior_failed_step": failed_compute_step}


def run(root, controls, asset_root, parent, node, seconds, failed_compute_step):
    if (not controls.is_relative_to(root) or not asset_root.is_relative_to(root / "datasets")
            or any(asset_root.glob("glm53-bf16-*"))):
        raise ValueError("Expected the shared archive before the first asset downloader starts")
    route = verify_route(controls, parent, node, failed_compute_step)
    original = json.loads(pin(controls / "publisher-metadata/shard-download-manifest.json", HF_MANIFEST_SHA256))
    proof = json.loads(pin(controls / "official-modelscope-equality-v1.json", EQUIVALENCE_SHA256))
    pin(CA, CA_SHA256)
    if (proof["matched_shards"] != 282 or proof["hf_manifest_sha256"] != HF_MANIFEST_SHA256
            or not proof["range"] or proof["range"]["ca_sha256"] != CA_SHA256
            or len(original["assets"]) != 282):
        raise ValueError("The official alternative still lacks complete equality evidence")
    fs = os.statvfs(asset_root)
    if fs.f_bavail * fs.f_frsize < original["shard_file_bytes"] + (32 << 30):
        raise ValueError("Shared storage lacks space for the pinned model and bounded staging")

    files = [dict(asset, url=SOURCE + "/" + asset["filename"], allowed_hosts=sorted(ALLOWED))
             for asset in original["assets"]]
    first = files[0]
    req = Request(first["url"], headers={"Range": "bytes=0-65535", "Accept-Encoding": "identity"})
    from acquire_public_training_data import AllowRedirect

    opener = build_opener(AllowRedirect(ALLOWED), HTTPSHandler(context=ssl.create_default_context(cafile=str(CA))))
    with opener.open(req, timeout=12) as response:
        endpoint = urlsplit(response.geturl())
        raw = response.read(65537)
        if (response.status != 206 or response.headers.get("Content-Range") != f"bytes 0-65535/{first['bytes']}"
                or len(raw) != 65536 or sha256(raw).hexdigest() != proof["range"]["span_sha"]
                or endpoint.hostname not in ALLOWED):
            raise ValueError("Native compute node did not see the exact same official prefix")

    batch = "glm53-bf16-official-abf42e6c-v1"
    manifest = controls / "official-modelscope-download-manifest-v1.json"
    manifest_pin = publish(manifest, dict(assets=files, canonical_hf_manifest_sha256=HF_MANIFEST_SHA256,
                                         publisher_equivalence_sha256=EQUIVALENCE_SHA256))
    argv = [sys.executable, "-B", str(Path(__file__).with_name("acquire_public_training_data.py")),
            "download", str(manifest), "--root", str(asset_root), "--jobs", "3", "--ranges-per-asset", "1",
            "--ca-file", str(CA), "--seconds", str(seconds), "--workbench-run", batch,
            "--workbench-name", "GLM-5.3 official BF16 weights", "--dataset-id", "glm53-bf16-official"]
    publish(controls / "downloader-intent-v1.json", dict(argv=argv, manifest_sha256=manifest_pin, batch=batch,
             cards=0, configured_assets=len(files), expected_asset_bytes=original["shard_file_bytes"],
             execution_prefix_bytes=len(raw), execution_prefix_sha256=sha256(raw).hexdigest(), **route))
    subprocess.run(argv, check=True, cwd=root)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("controls", type=Path)
    parser.add_argument("asset_root", type=Path)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--login-after-failed-step")
    args = parser.parse_args()
    if not 30 <= args.seconds <= 43200:
        parser.error("The one-shot Slurm window is at most 12 hours")
    run(args.root.resolve(strict=True), args.controls.resolve(strict=True), args.asset_root.resolve(strict=True),
        args.parent, args.node, args.seconds, args.login_after_failed_step)


if __name__ == "__main__":
    main()
