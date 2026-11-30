"""Bind the independently qualified VizWiz Arrow view to the original content-index runner."""
from base64 import b64decode
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


SCOPE = "88dfd6cec85b4fb391d031d260966208"
OLD = "d4d967c253544129aff446755fa9f9fe"
ROOT = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
RESULTS = ROOT / "results"
NAME = "gemma-vizwiz-native-index-" + SCOPE
STAGE, OUT = ROOT / "incoming" / NAME, RESULTS / (NAME + "-result")
CONTROL = RESULTS / (NAME + "-control")
VIEW = ROOT / "incoming/gemma-vizwiz-train-only-800-v1/train800-swift.jsonl"
RUNNER = "26af9b3611ba61683641ca893cc0af3867fa51305db1200b361ea0dbcd156ea1"
PACKET = "b753d4eca400264c17c204c47bb6b97939c6b039889da1d0026bca76b193a9b6"
ARROW = RESULTS / "vizwiz-arrow-v4-9840521c1d0a44b383805aa1993f175f" / "result.json"
ARROW_PIN = "e8f6aff68e3897a0a829d38d8f9126dd57427a7f5b4dad5353e139bde86798b6"
PARENT, NODE = "1103606", "f13r1n15"
LABEL = "training-gemma-vizwiz-native-index-cpu-v1-" + SCOPE[:12]


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def exact(path, size, digest=None):
    need(path.is_file() and not path.is_symlink() and path.resolve(strict=True) == path, "EXACT_CANONICAL_FILE")
    with path.open("rb") as stream:
        raw = stream.read(size + 1)
    need(0 < len(raw) <= size and (digest is None or sha256(raw).hexdigest() == digest), "EXACT_FILE_IDENTITY")
    return raw


def original_scheduler():
    env = dict(os.environ, TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="%Y-%m-%dT%H:%M:%S")
    columns = "JobIDRaw,JobName%100,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End"
    raw = subprocess.check_output(["sacct", "-nP", "-j", "1103606,1194900", "-S", "2026-11-25",
                                   "--format=" + columns], env=env, timeout=12)
    return raw.decode("ascii")


def no_original_submission():
    prior = "gemma-vizwiz-native-index-" + OLD
    need(not (ROOT / "incoming" / prior).exists() and not (RESULTS / (prior + "-result")).exists(),
         "ORIGINAL_CONTENT_INDEX_REQUIRES_RECONCILIATION")
    old_label = "training-gemma-vizwiz-native-index-cpu-v1-" + OLD[:12]
    need(not any(row.split("|")[1:2] == [old_label] for row in original_scheduler().splitlines()),
         "ORIGINAL_CONTENT_INDEX_ACCOUNTING_PRESENT")


def runner():
    path = CONTROL / "runner.py"
    exact(path, 32768, RUNNER)
    spec = importlib.util.spec_from_file_location("frozen_vizwiz_index_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage(payload):
    need(set(payload) == {"runner", "packet", "source_publication"}, "EXACT_STAGING_REQUEST")
    no_original_submission()
    a = json.loads(exact(ARROW, 32768, ARROW_PIN))
    need(a["rc"] == 0 and a["worker"]["passed"] is True and a["worker"]["actual_step"] == "1103606.6072",
         "EXACT_QUALIFIED_ARROW_PREDECESSOR")
    raw = b64decode(payload["runner"], validate=True)
    packet = b64decode(payload["packet"], validate=True)
    proof = b64decode(payload["source_publication"], validate=True)
    need(sha256(raw).hexdigest() == RUNNER and sha256(packet).hexdigest() == PACKET, "EXACT_PUBLISHED_SOURCE")
    need(not STAGE.exists() and not OUT.exists(), "NO_REPLAY_OF_INDEX_INSTALL_OR_RUN")
    CONTROL.mkdir(mode=0o700)
    path = CONTROL / "runner.py"
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    run = runner()
    installed = run.install_sources(STAGE.parent, SCOPE, packet, PACKET, proof, sha256(proof).hexdigest())
    return dict(install=installed, arrow_verified=True, Slurm_calls=0)


def launch():
    no_original_submission()
    run = runner()
    need(not OUT.exists() and not (CONTROL / "scope.json").exists(), "NO_REPLAY_OF_INDEX_SUBMISSION")
    need(not any(row.split("|")[1:2] == [LABEL] for row in original_scheduler().splitlines()),
         "EXACT_NUMERIC_STEP_ALREADY_EXISTS")
    readback = run.independent_readback(STAGE, SCOPE, VIEW, run.target_original_paths(), time.time())
    epoch = time.time()
    placement = dict(request=SCOPE, parent=PARENT, node=NODE, CPU_only_admitted=True, observed_epoch=epoch)
    scope = dict(schema=run.SCHEMA + "-scope", request=SCOPE, parent=PARENT, node=NODE, root_admitted=True,
                 replay_allowed=False, resources={"CPU": 4, "memory_MiB": 8192, "GPU": 0}, epoch=epoch,
                 deadline=epoch + 120, target_stage=str(STAGE), target_view=str(VIEW), target_output=str(OUT),
                 view_SHA256=run.VIEW_SHA, placement_receipt_SHA256=run.pin(run.encode(placement))["SHA256"],
                 readback_SHA256=run.pin(run.encode(readback))["SHA256"], publication_SHA256=readback["publication_SHA256"])
    run.check_live(scope, LABEL)
    for name, data in (("placement.json", placement), ("readback.json", readback), ("scope.json", scope)):
        run.write(CONTROL / name, run.encode(data))
    run.sync(CONTROL)
    return run.submit_once(STAGE, VIEW, run.target_original_paths(), scope, SCOPE, readback, OUT,
                           placement=run.check_live, submit=run.submit)


def terminal():
    run = runner()
    scope = json.loads(exact(CONTROL / "scope.json", 16384))
    intent = json.loads(exact(OUT / "SUBMISSION_INTENT.json", 16384))
    raw = original_scheduler()
    rows = [row.split("|") for row in raw.splitlines() if row.split("|")[1:2] == [LABEL]]
    need(len(rows) == 1 and re.fullmatch(PARENT + r"\.[0-9]+", rows[0][0]), "EXACT_ORIGINAL_NUMERIC_STEP")
    read = [name for name in ("RESULT.json", "FAILED.json") if (OUT / name).exists()]
    need(len(read) <= 1, "EXACT_SCOPED_WORKER_SUMMARY")
    worker = exact(OUT / read[0], 16384) if read else None
    index = exact(OUT / "native-index.json", 16384) if read == ["RESULT.json"] else None
    result = run.independent_terminal(STAGE, SCOPE, scope, intent, "|".join(rows[0]), rows[0][0],
                                      json.loads(worker) if worker else None, index)
    if worker:
        result["original_worker_SHA256"] = sha256(worker).hexdigest()
    if index:
        result["original_index_SHA256"] = sha256(index).hexdigest()
    return result


if __name__ == "__main__":
    need(os.getuid() == 154459, "EXACT_PROJECT_HOST_OWNER")
    os.umask(0o077)
    try:
        if MODE == "stage":
            value = stage(json.load(sys.stdin))
        else:
            need(MODE in {"launch", "terminal"} and not json.load(sys.stdin), "EXACT_CONTROL_MODE")
            value = launch() if MODE == "launch" else terminal()
    except ValueError as exc:
        code = str(exc)
        value = dict(passed=False, error=code if re.fullmatch("[A-Z0-9_]+", code) else type(exc).__name__)
    print(json.dumps(dict(request=REQUEST, index_scope=SCOPE, mode=MODE, result=value), sort_keys=True), flush=True)
