"""Stage the qualified hour sampler for the 79 allowed project nodes and start it once."""

import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import re

from run_hygon_bound_payload import document, send
from stage_sdxl_official_text_encoder import LOCAL, REPO, save, transport
from tuning_queue import user_held_nodes


FROZEN = {
    "run_training80_busy_long_host.py": "ef1262903a59046c2c57cb1b7a93d39147858551305b88d2f1d2a6f31676a099",
    "collect_training80_busy_long_window.py": "f3e47d96a52dcf7b4596707ffea671c4d8ff7c7511ab860c242dc8bf51c25e22",
    "collect_training80_busy_pulses.py": "37f1e205a7eac52914978587534f41f9cd60fa6e71650e0ddd628ae80557efaa",
    "verify_training80_busy_long_window.py": "d81057156631e0dbbfb7fb5b458b58ae6b957ed52eacd709459d186d764f04d8",
    "check_training80_point_clock.py": "0997f63efe318fb310d1e77d21021ebd4dafe753e57670952d319a343263a79f",
    "sample_training80_busy.py": "6e4a964b9fe4af69974a73dc1f5d3338d1c7cacc7d68426d0890c58cd158e324",
    "ledger.json": "11d4cc4798f6533dc4bcf31d82dc2c206035aa498ab3842878a7cb56d688f71d",
    "pci.json": "df2b483f320d54383a2ccaf6e80eab3a69e6efbb3f0caf6d7292c56eb96f9b39",
}
RUNNER = "run_training80_busy_long_host.py"
PULSE = "collect_training80_busy_pulses.py"
WINDOW = "collect_training80_busy_long_window.py"
VERIFY = "verify_training80_busy_long_window.py"
PARENTS = {"1103606": 39, "1194900": 40}
NODES = 79
CARDS = 632
POINTS = 1801
HOLD = "f12r2n10"


def pin(raw):
    return sha256(raw).hexdigest()


def rewrite(source, changes):
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError("Original sampler anchor differs: " + old)
        source = source.replace(old, new)
    return source


ORIGINAL_ROSTER = """from sample_training80_busy import node_map

def project_owners(raw):
    rows = node_map(json.loads(raw), {"1103606", "1194900"})
    if rows.pop("f12r2n10")[0] != "1103606" or len(rows) != 79:
        raise ValueError("Held node or project roster changed")
    return rows
"""


def derive(members):
    """Keep the hour and timing gates. Adjust only the allowed roster and resource checks."""
    if {name: pin(raw) for name, raw in members.items()} != FROZEN:
        raise ValueError("Frozen source or allocation bytes differ")
    result = dict(members)
    sizes = """def observer_memory(count):
    return {"9984M", "9.75G"} if count == 39 else {"10240M", "10G"} if count == 40 else set()

"""
    result[PULSE] = rewrite(result[PULSE].decode(), [
        ('from training_dispatch_allocation import allocation', ORIGINAL_ROSTER.rstrip()),
        ('_, groups, owners = allocation(ledger_raw)',
         'owners = project_owners(ledger_raw)\n    groups = {parent for parent, _ in owners.values()}\n    pins = {node: pins[node] for node in owners}'),
        ("def qualified_accounting(", sizes + "def qualified_accounting("),
        ('and hostnames(expression, deadline) == set(expected[parent])',
         'and hostnames(expression, deadline) == set(expected[parent]) | ({"f12r2n10"} if parent == "1103606" else set())'),
        ('resources.get("cpu") != "40" or resources.get("node") != "40"',
         'resources.get("cpu") != str(len(expected[parent])) or resources.get("node") != str(len(expected[parent]))'),
        ('resources.get("mem") not in {"10G", "10240M"}',
         'resources.get("mem") not in observer_memory(len(expected[parent]))'),
        ('"--nodes=40", "--ntasks=40"', '"--nodes=" + str(len(nodes)), "--ntasks=" + str(len(nodes))'),
    ]).encode()
    result[WINDOW] = rewrite(result[WINDOW].decode(), [
        ('PARENTS = {"1103606": 40, "1194900": 40}', 'PARENTS = ' + repr(PARENTS)),
        ('CARDS = 640', 'CARDS = 632'),
        ('len(receiver.owners) == 80', 'len(receiver.owners) == 79'),
        ('nodes=80, cards=CARDS', 'nodes=79, cards=CARDS'),
    ]).encode()
    result[VERIFY] = rewrite(result[VERIFY].decode(), [
        ('from training_dispatch_allocation import allocation', ORIGINAL_ROSTER.rstrip()),
        ('PARENTS = {"1103606": 40, "1194900": 40}', 'PARENTS = ' + repr(PARENTS)),
        ('CARDS = 640', 'CARDS = 632'),
        ('DEVICE_SECONDS = 2_304_000', 'DEVICE_SECONDS = 2_275_200'),
        ('intent["ready_nodes"] == 80', 'intent["ready_nodes"] == 79'),
        ('1280, duration, 1280 - duration', '2 * CARDS, duration, 2 * CARDS - duration'),
        ('_, _, owners = allocation(bounded(args.ledger))', 'owners = project_owners(bounded(args.ledger))'),
        (' owners, json.loads(raw), args.request, sha256(raw).hexdigest())',
         ' owners, {node: rows for node, rows in json.loads(raw).items() if node in owners}, args.request, sha256(raw).hexdigest())'),
    ]).encode()
    # The one-shot staging entry owns the launch timestamp and passes it to HOST.
    time_environment = ('FIRST = os.environ.get("TRAINING79_FIRST")\nLAST = os.environ.get("TRAINING79_LAST")\n'
                        'HARD_END = os.environ.get("TRAINING79_HARD_END")')
    runner = result[RUNNER].decode()
    old_dependencies = runner[runner.index("SOURCE_SHA = {"):runner.index("\nFIRST =")]
    deps = {name: pin(result[name]) for name in (PULSE, WINDOW, "check_training80_point_clock.py", "sample_training80_busy.py")}
    result[RUNNER] = rewrite(runner, [
        ("from training_dispatch_allocation import allocation", ORIGINAL_ROSTER.rstrip()),
        (old_dependencies, "SOURCE_SHA = " + repr(deps)),
        ('FIRST = "2026-11-25T07:32:30+08:00"\nLAST = "2026-11-25T07:35:00+08:00"\nHARD_END = "2026-11-25T08:36:30+08:00"', time_environment),
        ('_, _, owners = allocation(led)\n    short.require_pins(owners, pin_doc)',
         'owners = project_owners(led)\n    pin_doc = {node: pin_doc[node] for node in owners}\n    short.require_pins(owners, pin_doc)'),
        ('len(owners) == 80 and all(len(nodes) == 40 for nodes in expected.values())',
         'len(owners) == 79 and {parent: len(nodes) for parent, nodes in expected.items()} == window.PARENTS'),
        ('def zero_tres(field):\n    parts = field.split(",")\n    return len(parts) == 3 and set(parts) in (\n'
         '        {"cpu=40", "mem=10G", "node=40"}, {"cpu=40", "mem=10240M", "node=40"})',
         'def zero_tres(field, count):\n    parts = field.split(",")\n    return len(parts) == 3 and any(\n'
         '        set(parts) == {f"cpu={count}", f"mem={memory}", f"node={count}"} for memory in short.observer_memory(count))'),
        ('hosts(owner["NodeList"], deadline) != set(nodes)',
         'hosts(owner["NodeList"], deadline) != set(nodes) | ({"f12r2n10"} if parent == "1103606" else set())'),
        ('not zero_tres(row.get("TRES", ""))', 'not zero_tres(row.get("TRES", ""), len(nodes))'),
        ('zero_tres(actual[6])', 'zero_tres(actual[6], len(nodes))'),
        ('not zero_tres(row[6])', 'not zero_tres(row[6], len(nodes))'),
        ('zero_tres(current.get("TRES", ""))', 'zero_tres(current.get("TRES", ""), len(nodes))'),
        ('if len(receiver.ready) == 80:', 'if len(receiver.ready) == 79:'),
        ('require(len(receiver.ready) == 80 and not stop(), "80 bound Ready events did not arrive")',
         'require(len(receiver.ready) == 79 and not stop(), "79 bound Ready events did not arrive")'),
        ('require(args.points == window.POINTS and args.pins_sha == PCI_SHA and args.parent, "wrong worker scope")',
         'require(args.points == window.POINTS and args.pins_sha == PCI_SHA and args.parent\n'
         '                and __import__("socket").gethostname().split(".")[0] != "f12r2n10", "wrong worker scope")'),
    ]).encode()
    for name, data in result.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    return result


REMOTE = r"""
from base64 import b64decode
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

def save(path, value):
    with path.open("xb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())

packet = json.load(sys.stdin)
assert set(packet) == set(PINS)
members = {name: b64decode(raw, validate=True) for name, raw in packet.items()}
assert {name: sha256(raw).hexdigest() for name, raw in members.items()} == PINS
project = Path("/public/home/aclsylqidf/hygon-inference-refactor-20261014")
stage = project / "incoming" / ("training79-driver-hour-" + REQUEST)
out = project / "results" / ("training80-long-busy-" + REQUEST)
assert not os.path.lexists(out) and stage.parent.resolve(strict=True) == stage.parent
stage.mkdir(mode=0o700)
for name, raw in members.items():
    save(stage / name, raw)

def stamp(delta):
    return (datetime.now(timezone.utc) + timedelta(seconds=delta)).isoformat()

env = dict(os.environ, TRAINING79_FIRST=stamp(-10), TRAINING79_LAST=stamp(65),
           TRAINING79_HARD_END=stamp(3720), TZ="UTC", LC_ALL="C")
argv = [sys.executable, "-E", "-s", "-S", "-B", str(stage / RUNNER), "check", "--request", REQUEST,
        "--ledger", str(stage / "ledger.json"), "--pci-pins", str(stage / "pci.json"), "--output-dir", str(out)]
report = json.loads(subprocess.check_output(argv, env=env, timeout=15))
assert report["parents"] == {"1103606": 39, "1194900": 40} and report["GPU_requested"] == 0
assert report["points"] == 1801 and report["planned_device_seconds"] == 2275200
for parent, count in report["parents"].items():
    command = report["commands"][parent]
    assert "--nodes=" + str(count) in command and "--ntasks=" + str(count) in command and "--gres=none" in command
    nodes, = [x.split("=", 1)[1].split(",") for x in command if x.startswith("--nodelist=")]
    assert len(nodes) == len(set(nodes)) == count and "f12r2n10" not in nodes
report.pop("commands")
report.update(publication=PUBLICATION, source_SHA256=PINS)
save(stage / "stage-receipt.json", (json.dumps(report, sort_keys=True) + "\n").encode())
argv[6] = "run"
with (stage / "controller.log").open("xb") as stream:
    child = subprocess.Popen(argv, env=env, cwd=stage, stdin=subprocess.DEVNULL,
                             stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
ticks = int(Path(f"/proc/{child.pid}/stat").read_text().rsplit(")",1)[1].split()[19])
receipt = dict(request=REQUEST, controller_PID=child.pid, start_ticks=ticks, stage=stage.name, output=out.name,
               no_GPU_steps_requested=True, plan=report)
save(stage / "launch.json", (json.dumps(receipt, sort_keys=True) + "\n").encode())
print(json.dumps(receipt, sort_keys=True))
"""


def load_originals():
    source = {name: REPO / "tools" / name for name in FROZEN}
    source["ledger.json"] = REPO / "coordination/training/training80-replacement1194900-node-task-map-v1.json"
    source["pci.json"] = LOCAL / "training80-replacement1194900-pci-pins-v1.json"
    return {name: path.read_bytes() for name, path in source.items()}


def attempt_directory(journal, constants, resume_unsent):
    if not resume_unsent:
        return journal
    prior = json.loads((journal / "transport.json").read_bytes())
    first = json.loads((journal / "intent.json").read_bytes())
    if (prior["request"] != constants["REQUEST"] or prior["remote_outcome"] != "PAYLOAD_NOT_SENT"
            or any(prior[name] is not False for name in ("remote_received", "payload_send_attempted", "payload_flushed"))
            or first["PINS"] != constants["PINS"]):
        raise ValueError("The original payload may have executed or its source differs")
    return journal.with_name(journal.name + "-preauth-retry")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--publication", required=True)
    cli.add_argument("--request", required=True)
    cli.add_argument("--resume-unsent", action="store_true")
    args = cli.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.publication) or not re.fullmatch("[0-9a-f]{32}", args.request):
        cli.error("exact source publication and original observer request required")
    if user_held_nodes() != {HOLD}:
        raise ValueError("Current reservation differs from the published sampler scope")
    sources = derive(load_originals())
    constants = dict(REQUEST=args.request, PUBLICATION=args.publication, RUNNER=RUNNER,
                     PINS={name: pin(data) for name, data in sources.items()})
    program = "\n".join(f"{key}={value!r}" for key, value in constants.items()) + "\n" + REMOTE
    compile(program, "<training79 target staging>", "exec")
    payload = document({name: b64encode(raw).decode("ascii") for name, raw in sources.items()})
    journal = attempt_directory(LOCAL / ("training79-driver-hour-launch-" + args.request), constants, args.resume_unsent)
    journal.mkdir()
    save(journal / "intent.json", document(constants))
    result = send(transport(), request=args.request, program=program, data=payload,
                  send_token=journal / "send.json", authority_seconds=22, outcome_seconds=80)
    save(journal / "transport.json", document(result))
    print(json.dumps(result.get("response") or dict(request=args.request, outcome=result["remote_outcome"]), sort_keys=True))


if __name__ == "__main__":
    main()
