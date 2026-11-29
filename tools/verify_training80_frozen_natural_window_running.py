"""Read actual workers begun by one published natural renewal window."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from uuid import uuid4

from dispatch_training80_frozen_natural_53_window import PLAN, PLAN_SHA, read
from stage_sdxl_official_text_encoder import LOCAL, document, save, send, transport


SOURCE = r"""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time

ROOT = Path('/public/home/aclsylqidf/hygon-inference-refactor-20261014/results')
env = {**os.environ, 'TZ': 'UTC', 'LC_ALL': 'C', 'SLURM_TIME_FORMAT': 'standard'}

def cmd(*args):
    p = subprocess.run(args, capture_output=True, text=True, timeout=12, check=True, env=env)
    if p.stderr or len(p.stdout) >= 1048576:
        raise ValueError('Expected a clean, bounded scheduler read')
    return p.stdout.splitlines()

def fields(value):
    return dict(part.split('=', 1) for part in value.split() if '=' in part)

def read(path):
    info = path.lstat()
    if (path.resolve(strict=True) != path or not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid() or not 0 < info.st_size <= 16384):
        raise ValueError('Expected exact bounded original worker member')
    with path.open('rb') as stream:
        raw = stream.read(16385)
    after = path.lstat()
    keys = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
    if len(raw) != info.st_size or any(getattr(info, k) != getattr(after, k) for k in keys):
        raise ValueError('Original worker member changed during read')
    return json.loads(raw), sha256(raw).hexdigest()

def owner(item, controller):
    parent, node, request = (item[key] for key in ('parent', 'node', 'request'))
    label = 'training80-dcu-standby-' + request[:12] + '-' + node
    folder = ROOT / ('training80-dcu-standby-' + request) / node
    e, ep = read(folder / 'expected.json')
    w, wp = read(folder / 'worker.json')
    step = w['step']
    if ((e['request'], e['label'], e['parent'], e['node'], e['seconds'], w['node'], w['synthetic']) !=
            (request, label, parent, node, item['worker_seconds'], node, True) or
            len(e['pci']) != 8 or len(set(e['pci'])) != 8 or not re.fullmatch(parent + r'\.\d+', step)):
        raise ValueError('Worker identity differs from the exact submission')
    rows = cmd('sacct', '-nP', '-j', step, '-o', 'JobIDRaw,JobName%128,State,ExitCode,ElapsedRaw,NodeList,AllocTRES,Start,End')
    row, = [text.split('|') for text in rows if text.startswith(step + '|')]
    active, = [entry for entry in controller if entry.get('StepId') == step]
    if (row[1:4] != [label, 'RUNNING', '0:0'] or row[5:7] != [node, 'cpu=8,gres/dcu=8,mem=16G,node=1']
            or active.get('NodeList') != node or active.get('State') != 'RUNNING'
            or 'gres/dcu=8' not in active.get('TRES', '').split(',')):
        raise ValueError('Controller and accounting do not both show all eight cards running')
    return dict(request=request, accounting=row, worker_SHA256=wp, expected_SHA256=ep,
                predicted_end_epoch=w['epoch'] + e['seconds'], numbered_standby_DCU=8)

data = json.load(sys.stdin)
results = {}
parents = {}
for item in data['items']:
    try:
        parent = item['parent']
        if parent not in parents:
            parents[parent] = [fields(line) for line in cmd('scontrol', 'show', 'step', parent, '--oneliner')]
        results[item['node']] = owner(item, parents[parent])
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        results[item['node']] = dict(request=item['request'], error_type=type(exc).__name__,
                                      error_SHA256=sha256(str(exc).encode()).hexdigest())
print(json.dumps(dict(request=REQUEST, rc=0, checked_epoch=time.time(), window=data['window'],
                      results=results, driver_busy_measured=False), sort_keys=True), flush=True)
"""


def select(original, plan):
    if original.get("remote_outcome") != "RESPONSE_OBSERVED":
        raise ValueError("The original response remains unobserved")
    response = original["response"]
    window = response["window"]
    if response["rc"] != 0 or type(window) is not int or not 0 <= window < len(plan["windows"]):
        raise ValueError("Expected an actual response for a published window")
    allowed = {plan["policies"][i]["predecessor"]["node"]: plan["policies"][i]
               for i in plan["windows"][window]}
    if set(allowed) != set(response["result"]):
        raise ValueError("Worker denominator differs from the claim")
    actual = []
    for node, result in response["result"].items():
        policy = allowed[node]
        if result["request"] != policy["request"]:
            raise ValueError("Unexpected successor request")
        if result.get("submission") is None:
            continue
        item = result["submission"]
        label = f"training80-dcu-standby-{policy['request'][:12]}-{node}"
        if ((item["node"], item["parent"], item["label"]) !=
                (node, policy["predecessor"]["parent"], label)
                or not 9000 <= item["worker_seconds"] <= 10800):
            raise ValueError("Unexpected original submitted worker")
        actual.append(dict(request=policy["request"], parent=item["parent"], node=node,
                           worker_seconds=item["worker_seconds"]))
    return window, actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    path = args.receipt.resolve(strict=True)
    if not path.is_relative_to(LOCAL.resolve(strict=True)) or not re.fullmatch(
            r"training80-next53-window-[0-9]{2}-[0-9a-f]{32}\.json", path.name):
        raise ValueError("Expected one exact local dispatch response")
    raw = path.read_bytes()
    if len(raw) > 131072:
        raise ValueError("Original response exceeds the receipt bound")
    window, items = select(json.loads(raw), json.loads(read(PLAN, PLAN_SHA)))
    if not items:
        print(json.dumps(dict(window=window, expected_workers=0, actual_workers=0)))
        return 0
    request = uuid4().hex
    report = LOCAL / f"training80-next53-window-{window:02d}-independent-{request}"
    observation = send(transport(), request=request, program=f"REQUEST={request!r}\n" + SOURCE,
                       data=document(dict(window=window, items=items)),
                       send_token=report.with_name(report.name + "-send.json"), authority_seconds=22,
                       outcome_seconds=70)
    record = {"original_response_SHA256": sha256(raw).hexdigest(), "observation": observation}
    save(report.with_suffix(".json"), document(record))
    print(json.dumps({k: observation[k] for k in ("request", "remote_outcome", "response")}, sort_keys=True))
    return int(observation["remote_outcome"] != "RESPONSE_OBSERVED")


if __name__ == "__main__":
    raise SystemExit(main())
