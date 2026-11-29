"""Reuse the established standby gate after the exact MiniCPM native attempt released n19."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from stage_sdxl_official_text_encoder import LOCAL, document, save, send, transport


ROOT = Path(__file__).resolve().parents[1]
CLAIM = ROOT / "coordination/tasks/training80-n19-5637-post-clearance-refill-v1.json"
DIRECT = ROOT / "code/bw1000/fleet-dcu-standby-two-protected-rollovers-v1.py"
DIRECT_SHA = "aba5c688fd2065787aaeb46ab67df3794977431be83a01eaabcc0b37cb54bc7e"
ACTUAL = ROOT / "results/bw1000/2026-11-29/specialized-minicpm-order2-5637-eight-rank-initial-order-and-miopen-erofs.json"
ACTUAL_SHA = "3b42860ac5208f29a50fd760e309f2f6423c1831feba66e1b53694c3f189d311"
SCOPE = "60e42ea424e64f73b7f6c14cccffbc54"

REMOTE = r"""
from hashlib import sha256
import json
import os
import sys
import traceback

packet = json.load(sys.stdin)
try:
    for name, pin in (("claim", CLAIM_SHA), ("direct", DIRECT_SHA), ("actual", ACTUAL_SHA)):
        if sha256(packet[name].encode()).hexdigest() != pin:
            raise ValueError("Bound bytes differ")
    claim, actual = (json.loads(packet[k]) for k in ("claim", "actual"))
    evidence = actual["later_zero_GRES_clearance"]
    policy = claim["policy"]
    scope = {"__name__": "qualified_single_standby_guard"}
    exec(compile(packet["direct"], "<exact original guard>", "exec"), scope)
    os.umask(0o077)
    os.environ.update(TZ="UTC", LC_ALL="C", SLURM_TIME_FORMAT="standard")
    scope["read"](scope["PROBE"], 65536, scope["PINS"][scope["PROBE"]])
    scope["PORTS"] = [43843, 43844, 49337]
    need = scope["need"]
    need(policy["request"] == REQUEST
         and policy["predecessor"] == {"node":"f13r1n19", "parent":"1103606", "step":"1103606.5637"}
         and policy["protected"] == {} and policy["allow_live_controls"] is False,
         "Fixed refill scope differs")

    def original_terminal(policy, history):
        gpu = actual["actual_GPU_step"]
        old_post = actual["original_failed_post"]
        clear = evidence["accounting"]
        need(gpu[0:1]+gpu[2:4] == ["1103606.5637", "FAILED", "1:0"]
             and old_post[0:1]+old_post[2:4] == ["1103606.5647", "CANCELLED by 0", "0:9"]
             and clear[0:1]+clear[2:4] == ["1103606.5650", "COMPLETED", "0:0"]
             and clear[5:7] == ["f13r1n19", "cpu=1,mem=256M,node=1"]
             and all([row for row in history if row[0] == wanted[0]] == [wanted]
                     for wanted in (gpu, old_post, clear))
             and evidence["ports_checked"] == scope["PORTS"]
             and evidence["kfd"] == evidence["project_device_fd_processes"] == 0,
             "Business or independent clearance rows differ")
        run = scope["RESULTS"] / ("training-minicpm-off-order2-cache-" + ORIGINAL[:12])
        native = actual["owner_terminal_pins"]["native_outcome"]
        data = scope["read"](run/"training-outcome.json", 65536, native["SHA256"])
        report = json.loads(data)
        need(report["request"] == ORIGINAL and report["completed"] is False and report["clean_post"] is False
             and report["phases"]["gpu"]["row"] == gpu and len(data) == native["bytes"],
             "Original owner terminal differs")
        pre = json.loads(scope["read"](run/"before.json", 65536))
        pins = sorted(pre["pci"])
        need(pre["request"] == ORIGINAL and pre["step"] == actual["actual_pre_step"][0]
             and pre["node"] == "f13r1n19" and pre["master_port"] == 49337
             and len(pins) == len(set(pins)) == 8 and all(scope["PCI"].fullmatch(p) for p in pins)
             and sha256(json.dumps(pins).encode()).hexdigest() == evidence["pci_inventory_SHA256"],
             "Original placement PCI evidence differs")
        return gpu, pins, native["SHA256"]

    scope["predecessor"] = original_terminal
    result = scope["renew"](policy, PUBLICATION)
    value = dict(request=REQUEST, rc=0, result=result)
except Exception as error:
    value = dict(request=REQUEST, rc=9, error_type=type(error).__name__,
                 error_SHA256=sha256(str(error).encode()).hexdigest(),
                 frames=[(f.name, f.lineno) for f in traceback.extract_tb(error.__traceback__)][-5:])
print(json.dumps(value, sort_keys=True), flush=True)
"""


def frozen(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Pinned input bytes differ")
    return raw.decode()


def payload(claim_sha, publication):
    claim = frozen(CLAIM, claim_sha)
    value = json.loads(claim)
    if value["schema"] != "bw1000.training80.n19_refill_after_5637.v1" or value["original_evidence_SHA256"] != ACTUAL_SHA:
        raise ValueError("Unexpected business clearance or claim schema")
    request = value["policy"]["request"]
    if not re.fullmatch(r"[0-9a-f]{32}", request) or not re.fullmatch(r"[0-9a-f]{40}", publication):
        raise ValueError("Expected exact fresh request and ordinary published commit")
    source = (f"REQUEST={request!r}\nCLAIM_SHA={claim_sha!r}\nDIRECT_SHA={DIRECT_SHA!r}\n"
              f"ACTUAL_SHA={ACTUAL_SHA!r}\nPUBLICATION={publication!r}\nORIGINAL={SCOPE!r}\n" + REMOTE)
    return request, source, document(dict(claim=claim, direct=frozen(DIRECT, DIRECT_SHA), actual=frozen(ACTUAL, ACTUAL_SHA)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim-sha", required=True)
    parser.add_argument("--publication", required=True)
    args = parser.parse_args()
    request, source, data = payload(args.claim_sha, args.publication)
    out = LOCAL / ("training80-n19-after-5637-original-refill-" + request)
    r = send(transport(), request=request, program=source, data=data,
             send_token=out.with_name(out.name + "-send.json"), authority_seconds=22, outcome_seconds=150)
    save(out.with_suffix(".json"), document(r))
    print(json.dumps({key: r[key] for key in ("request", "remote_outcome", "response")}, sort_keys=True), flush=True)
    return int(r["remote_outcome"] != "RESPONSE_OBSERVED" or r["response"]["rc"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
