"""Install the published CP25 evaluation sources and verify their target assets."""

from base64 import b64decode, b64encode
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


PROJECT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
SOURCE = "code/bw1000/training-minicpm-off-eval14-cp25-v1"
DEPS = {
    "code/bw1000/training-domain-pilot-v1/internvl_gqa_miopen_home.py":
        "8bb74a51d200842edbdeb3cdb93e5f5264eeefa4efab41e985de61ecea522b61",
    "code/bw1000/training-minicpm-usgs-native88-CPU-v1/providers.py":
        "4196a19e4f3fae4eb399ef76f752bbd4f009267abaebd4379237d71373951479",
    "code/bw1000/training-minicpm-final-tail-r2/MODEL_FILES.json":
        "ddcb8756dc66474f348bd81bb1730874ba78af8b46567e6a99596cedf5594ae6",
}


def pin(body):
    return {"SHA256": sha256(body).hexdigest(), "bytes": len(body)}


def encode(row):
    return (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode()


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def packet(repo, claim_raw, publication):
    from bundle import render

    files = {SOURCE + "/" + name: body for name, body in render().items()}
    for name, expected in DEPS.items():
        body = (repo / name).read_bytes()
        need(pin(body)["SHA256"] == expected, "Frozen provider changed")
        files[name] = body
    claim = json.loads(claim_raw)
    need(pin(files[SOURCE + "/SOURCE_FILES.json"])["SHA256"] == claim["source_manifest_SHA256"],
         "Published evaluation manifest differs")
    payload = {"claim": b64encode(claim_raw).decode(), "files": {name: b64encode(body).decode() for name, body in files.items()}}
    pins = {name: pin(body) for name, body in files.items()}
    binding = (claim["transport"], pin(claim_raw)["SHA256"], publication, pins)
    return f"BINDING = {binding!r}\n" + Path(__file__).read_text(encoding="utf-8"), encode(payload)


def put(path, body):
    with path.open("xb") as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())


def read_small(path):
    with path.open("rb") as stream:
        raw = stream.read((1 << 16) + 1)
    need(len(raw) <= 1 << 16, "Stage log exceeds its bound")
    return raw


def execute(payload, transport, claim_sha, publication, pins):
    raw = b64decode(payload["claim"], validate=True)
    claim = json.loads(raw)
    request = claim["request"]
    need(os.getuid() == 154459 and re.fullmatch(r"[0-9a-f]{40}", publication)
         and re.fullmatch(r"[0-9a-f]{32}", request) and claim["transport"] == transport != request
         and pin(raw)["SHA256"] == claim_sha and claim["stage_GO"] is True and claim["GPU_GO"] is False,
         "Stage authority differs")
    files = {name: b64decode(body, validate=True) for name, body in payload["files"].items()}
    need(set(files) == set(pins) and all(pin(body) == pins[name] for name, body in files.items()), "Source pin mismatch")
    ticket = PROJECT / "incoming" / ("minicpm-cp25-eval-source-" + request)
    ticket.mkdir(mode=0o700)
    put(ticket / "claim.json", raw)
    checkout = ticket / "checkout"
    for name, body in files.items():
        path = PurePosixPath(name)
        need(not path.is_absolute() and ".." not in path.parts and path.as_posix() == name, "Source path differs")
        target = checkout / name
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        put(target, body)
        need(pin(target.read_bytes()) == pins[name], "Target source readback differs")
    result = dict(request=transport, evaluation_request=request, scope="source_stage_only", actual_GPU=0,
                  stage_success=False)
    try:
        argv = ["/usr/local/python3.12/bin/python3", "-B", str(checkout / SOURCE / "host.py"), "install",
                "--request", request, "--publication", publication,
                "--source-manifest", claim["source_manifest_SHA256"], "--cp-manifest-sha", claim["checkpoint_inventory_SHA256"]]
        with (ticket / "stdout.log").open("xb") as out, (ticket / "stderr.log").open("xb") as err:
            p = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=245,
                               cwd=checkout, env={**os.environ, "TZ": "UTC", "PYTHONDONTWRITEBYTECODE": "1"})
        result["rc"] = p.returncode
        if p.returncode == 0:
            stage = json.loads(read_small(ticket / "stdout.log"))
            path = PROJECT / "incoming" / ("training-minicpm-off-eval14-cp25-" + request[:12]) / "STAGE.json"
            current = read_small(path)
            disk = json.loads(current)
            need(stage["request"] == disk["request"] == request and stage["stage"] == pin(current)
                 and disk["planned"] == 28 and disk["actual_GPU"] == 0 and disk["gold_read"] is False,
                 "Stage self-report differs from target bytes")
            result.update(stage_success=True, stage_sha=stage["stage"]["SHA256"], planned=28, answerless=True)
        else:
            err = read_small(ticket / "stderr.log")
            result["stderr"] = pin(err)
            result["error_kinds"] = [kind for kind in ("PermissionError", "FileNotFoundError", "ValueError", "TimeoutError")
                                     if kind.encode() in err]
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        result.update(error_type=type(error).__name__, error_SHA256=pin(str(error).encode())["SHA256"])
    put(ticket / "terminal.json", encode(result))
    return result


if __name__ == "__main__":
    incoming = sys.stdin.buffer.read(320001)
    need(0 < len(incoming) <= 320000, "Stage packet size")
    print(encode(execute(json.loads(incoming), *BINDING)).decode(), end="", flush=True)
