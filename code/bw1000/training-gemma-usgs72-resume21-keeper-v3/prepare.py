"""Build an exact owner package or render a non-authorizing successor layout."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
R = PurePosixPath("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
RENDER = HERE.parent / "training-gemma-usgs72-resume21-cold-cache-v2/render_worker.py"
RENDER_SHA = "35c5be7d596587ed51b5ed8418400cc9739bc0002a97ac6488d83906e8cb955b"


def keeper_module():
    path = HERE / "keeper.py"
    spec = importlib.util.spec_from_file_location("frozen_gemma_v3_keeper_inputs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rendered():
    k = keeper_module()
    raw = RENDER.read_bytes()
    k.need(sha256(raw).hexdigest() == RENDER_SHA, "EXACT_COLD_V2_PUBLISHED_WORKER_RENDERER")
    scope = {"__name__": "pinned_worker_renderer", "__file__": str(RENDER)}
    exec(compile(raw, str(RENDER), "exec"), scope)
    result = scope["render"]()
    facts = {name: dict(bytes=len(body), SHA256=sha256(body).hexdigest()) for name, body in result.items()}
    manifest = (json.dumps(facts, sort_keys=True, indent=2) + "\n").encode()
    k.need(facts == k.WORKER_MEMBERS and sha256(manifest).hexdigest() == k.WORKER_SHA,
           "EXACT_V3_UNCHANGED_WORKER_AND_PRIVATE_CACHE_BYTES")
    return {**result, "SOURCE_FILES.json": manifest}


def worker_output(directory):
    result = rendered()
    directory.mkdir(mode=0o700)
    for name, body in result.items():
        with (directory / name).open("xb") as stream:
            stream.write(body)
    return dict(source_manifest_SHA256=sha256(result["SOURCE_FILES.json"]).hexdigest(),
                members={key: len(body) for key, body in result.items()}, GPU_GO=False)


def plan(request, port, light, context):
    import re

    k = keeper_module()
    k.need(re.fullmatch("[0-9a-f]{32}", request) and not request.startswith(
        (k.PREDECESSOR[:12], k.FAILED_V2[:12], k.CACHE_CPU_REQUEST[:12], "247fa3682a11", "66e39b4b1aeb"))
        and 20000 <= port <= 60999 and port != 29932 and light.is_absolute() and context.is_absolute(),
        "FRESH_SUCCESSOR_REQUEST_AND_PORT_AND_CANONICAL_ARGUMENTS")
    root = R / "results" / ("training-gemma-usgs72-resume21-light-" + request)
    worker = R / "incoming" / ("training-gemma-usgs72-resume21-owner-stage-" + request) / "owner"
    return dict(request=request, port=port, holder_requires_current_independent_read=True,
                stage_CPU=2, stage_memory_MiB=8192, stage_GPU=0, stage_label="gemma-usgs72-resume21-" + request[:12] + "-stage",
                stage_argv=["python3", "-B", str(worker / "owner.py"), "stage", "--request", request, "--port",
                            str(port), "--manifest-sha", k.WORKER_SHA, "--light", str(light), "--context", str(context),
                            "--budget", "150"],
                static_argv=["/usr/local/python3.12/bin/python3", "-I", "-S", "-B", str(worker / "owner.py"),
                             "mount-preflight", "--request", request, "--stage-sha", "<ACTUAL_NEW_STAGE_SHA256>",
                             "--manifest-sha", k.WORKER_SHA, "--out", str(root / "stage/login-mount-preflight.json")],
                installed_worker=str(worker), staged_root=str(root), root_GO=False, GPU_GO=False,
                actual_stage_SHA256=None, actual_holder_step=None, actual_holder_owner_SHA256=None,
                actual_holder_worker_SHA256=None, actual_holder_live_witness_SHA256=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    renderer = sub.add_parser("render-worker")
    renderer.add_argument("--output", type=Path, required=True)
    layout = sub.add_parser("plan")
    layout.add_argument("--request", required=True)
    layout.add_argument("--port", type=int, required=True)
    layout.add_argument("--light", type=PurePosixPath, required=True)
    layout.add_argument("--context", type=PurePosixPath, required=True)
    args = parser.parse_args()
    result = worker_output(args.output) if args.mode == "render-worker" else plan(args.request, args.port, args.light, args.context)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
