"""Renew only the admission and accounting of the frozen two-clip M39 encoder."""

import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from uuid import uuid4

import gates


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OLD = REPO / "local-only/hunyuan-polyhaven-two-vae-candidate-frozen-v1"
PRIOR_CLAIM = REPO / "coordination/tasks/training-hunyuanvideo-polyhaven-two-native-vae-v1.json"
READBACK = HERE.parent / "training-hunyuanvideo-polyhaven-vae-pilot-v1/readback.py"
NEW_CLAIM = REPO / "coordination/tasks/training-hunyuanvideo-polyhaven-two-native-vae-n14-v2.json"
OBSERVATION = REPO / "local-only/hunyuan-m39-exact-n14-media-vae-and-current-holders-94328ba83b324b6b8dd01b2d7291737d.json"
OBSERVATION_SHA = "b6097f6fbd64d599aa5db6b93f40554c8ceafe2610f687e5ad935888b2423416"
OLD_CONTROLLER = "68273689bcdcd900b7a848b295747babca5798289a92f7771654e84217166440"


def pin(raw):
    return {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}


def read_pinned(path, expected):
    raw = path.read_bytes()
    if pin(raw) != expected:
        raise ValueError("original bytes differ: " + path.name)
    return raw


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError("exact original source anchor changed: " + old[:45])
    return text.replace(old, new, 1)


HOLDER_SOURCE = """
def verified_predecessor():
    def includes_node(spec):
        if spec in ("", "None", "(null)", "None assigned"):
            return False
        if re.fullmatch(r"f[0-9]{2}r[0-9]+n[0-9]{2}", spec):
            return spec == NODE
        need(re.fullmatch(r"f[0-9rnf,\\[\\]-]+", spec), "EXACT_ACCOUNTING_NODESET")
        hosts = query(["scontrol", "show", "hostnames", spec])
        need(0 < len(hosts) <= 640 and len(hosts) == len(set(hosts)), "BOUNDED_ACCOUNTING_NODESET")
        return NODE in hosts

    row = standby_terminal(accounting(PARENT, "2026-12-01T19:40:00"), includes_node)
    candidates = [root for root in RESULTS.glob(LATEST_FOLDER_PREFIX + "*")
                  if re.fullmatch(LATEST_FOLDER_PREFIX + r"[0-9a-f]{20}", root.name)]
    need(len(candidates) == 1, "EXACT_CURRENT_STANDBY_BUSINESS_SCOPE")
    root, = candidates
    need(root.resolve(strict=True) == root and root.is_dir(), "CANONICAL_STANDBY_SCOPE")
    identity = root.name.removeprefix("training80-dcu-standby-")
    values, pins = {}, {}
    for name in ("expected.json", "submit.json", "worker.json", "terminal.json"):
        raw = read(root / NODE / name, 16384)
        values[name], pins[name] = json.loads(raw), pin(raw)
    original, worker, terminal = (values[name] for name in ("expected.json", "worker.json", "terminal.json"))
    submit = values["submit.json"]
    need(original["request"] == identity and original["label"] == submit["label"] == LATEST_LABEL
         and original["parent"] == submit["parent"] == PARENT
         and original["node"] == submit["node"] == worker["node"] == terminal["node"] == NODE
         and worker["step"] == terminal["step"] == LATEST_STEP and worker["synthetic"] is True
         and terminal["state"] == "WORKER_RETURNED"
         and full_worker_window(original["seconds"], worker["epoch"], terminal["epoch"])
         and worker["epoch"] <= terminal["epoch"] <= datetime.strptime(row[8], TIME).replace(tzinfo=timezone.utc).timestamp()+2,
         "EXACT_CURRENT_STANDBY_FULL_WINDOW_AND_WORKER_RETURNED")
    pci = sorted(original["pci"])
    need(len(pci) == len(set(pci)) == 8 and pci == sorted(worker["pci"]) and
         all(re.fullmatch(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\\.[0-7]", item) for item in pci),
         "EXACT_CURRENT_STANDBY_PCI")
    for index, device in enumerate(worker["pci"]):
        name = f"card-{index}.json"
        raw = read(root / NODE / name, 16384)
        card = json.loads(raw)
        need(card["pci"] == device and card["ready"] is True and card["active"] is False
             and card["synthetic"] is True and type(card["calls"]) is int and card["calls"] > 0
             and worker["epoch"] <= card["epoch"] <= terminal["epoch"], "EXACT_FINAL_STANDBY_CARD")
        pins[name] = pin(raw)
    return row, dict(scope=identity, pci=pci, receipts=pins)


def bounded_gpu_terminal(label, start, deadline):
    for attempt in range(6):
        if time.time() + 10 >= deadline:
            break
        rows = accounting(PARENT, start)
        row = exact_gpu_terminal(rows, label)
        if row is not None:
            return row
        if attempt < 5:
            time.sleep(.5)
    return None


"""


def renew(original, policy):
    src = original.decode()
    start = src.index("def verified_predecessor():")
    end = src.index("def exact_stage_claim(", start)
    src = src[:start] + HOLDER_SOURCE + src[end:]
    src = replace(src, "TIME = \"%Y-%m-%dT%H:%M:%S\"", policy.decode().strip() + '\n\nTIME = "%Y-%m-%dT%H:%M:%S"')
    src = replace(src, 'PREDECESSOR = [\'1103606.6738\', \'training80-dcu-standby-d7608abdde9f-f13r3n14\']\n', '')
    src = replace(src, '    need(re.fullmatch(r"[0-9a-f]{32}", request) and re.fullmatch(r"[0-9a-f]{40}", payload["publication"]), "EXACT_NEW_SCOPE")',
        '''    need(re.fullmatch(r"[0-9a-f]{32}", request) and request != OLD_M39
         and re.fullmatch(r"[0-9a-f]{40}", payload["publication"])
         and payload["ordinary_exclusion_until_post"] is True, "EXACT_NEW_SCOPE_AND_ORDINARY_EXCLUSION")''')
    src = replace(src, '    pins, sources = exact_stage_claim(payload)\n    previous = verified_predecessor()',
                  '    epoch = time.time()\n    pins, sources = exact_stage_claim(payload)')
    src = replace(src, '        placement.live_views(query, os.getuid(), time.time())',
         '''        placement.live_views(query, os.getuid(), epoch)
        previous, custody = verified_predecessor()
        need(time.time() < epoch + 475, "BOUNDED_SAME_EPOCH_ADMISSION")''')
    src = replace(src, '        epoch = time.time()\n        intent = dict(', '        intent = dict(')
    src = replace(src, 'original_standby=previous, staged_media_SHA256=MEDIA_SHA, replay_allowed=False)',
        'original_standby=previous, standby_custody=custody, staged_media_SHA256=MEDIA_SHA, replay_allowed=False)')
    src = replace(src, '''            gpu = phase == "gpu"
            return ["srun"''', '''            gpu = phase == "gpu"
            gpu_wall = "00:%02d:00" % gpu_minutes(epoch + 600, time.time()) if gpu else "00:01:00"
            return ["srun", "--threads=1", "--chdir=/"''')
    src = replace(src, '"--time=" + ("00:10:00" if gpu else "00:01:00")', '"--time=" + gpu_wall')
    src = replace(src, '''        env = \'\'\'set -euo pipefail''',
        '''        pre_witness = json.loads(read(root / "pre.json", 16384))
        need(pre_witness["node"] == NODE and pre_witness["pci"] == custody["pci"]
             and pre_witness["kfd_holder_count"] == 0, "CURRENT_PHYSICAL_PRE_MATCHES_RELEASED_STANDBY")
        env = \'\'\'set -euo pipefail''')
    src = replace(src, 'epoch + 615 - time.time()', 'epoch + 535 - time.time()')
    src = replace(src, '''    post = None if rc is None else run_command(slurm("post"), root, "post", 28)''',
        '''    terminal = None
    accounting_error = None
    try:
        terminal = bounded_gpu_terminal(job + "-gpu", start, epoch + 570)
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        accounting_error = type(exc).__name__
    write(root / "gpu-accounting.json", encoded(dict(row=terminal,
          terminal_visible=terminal is not None, error=accounting_error, no_replay=True)))
    post = None
    if terminal is not None and time.time() < epoch + 570:
        post = run_command(slurm("post"), root, "post", min(28, max(1, epoch + 595 - time.time())))''')
    src = replace(src, '                  accounting=rows, worker=worker, old_standby=previous)',
        '                  accounting=rows, worker=worker, old_standby=previous, original_GPU_terminal=terminal,\n'
        '                  GPU_accounting_unknown=terminal is None, no_replay=True)')
    src = replace(src, '    rows = [r for r in accounting(PARENT, start) if r[1].startswith(job + "-")]\n    event =',
        '''    rows = [] if terminal is None else [terminal]
    final_accounting_error = None
    if time.time() + 11 < epoch + 600:
        try:
            rows = [r for r in accounting(PARENT, start) if r[1].startswith(job + "-")]
        except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
            final_accounting_error = type(exc).__name__
    event =''')
    src = replace(src, '                  GPU_accounting_unknown=terminal is None, no_replay=True)',
        '                  GPU_accounting_unknown=terminal is None, final_accounting_error=final_accounting_error, no_replay=True)')
    compile(src, "<M39 renewed controller>", "exec")
    return src.encode()


def render(output, request):
    if not re.fullmatch(r"[0-9a-f]{32}", request) or request == gates.OLD_M39:
        raise ValueError("fresh M39 business request required")
    original = json.loads(PRIOR_CLAIM.read_bytes())
    if original["controller_pin"]["SHA256"] != OLD_CONTROLLER or original["request"] != gates.OLD_M39:
        raise ValueError("exact original M39 source lineage")
    evidence = OBSERVATION.read_bytes()
    if pin(evidence)["SHA256"] != OBSERVATION_SHA:
        raise ValueError("exact current n14 observation pin")
    proof = json.loads(evidence)
    current = proof["response"]
    if (proof["rc"] != 0 or proof["remote_outcome"] != "RESPONSE_OBSERVED"
            or current["historical_namespace_present"] or current["historical_numbered_rows"]
            or current["current_controller_steps"][0]["StepId"] != gates.LATEST_STEP
            or current["media"]["matched_extent_and_sha"] != 20 or set(current["filesystems"].values()) != {"nfs"}):
        raise ValueError("original scope and target media evidence differs")
    members = {name: read_pinned(OLD/name, stamp) for name, stamp in original["source_pins"].items()}
    controller = renew(read_pinned(OLD/"encode_controller.py", original["controller_pin"]), (HERE/"gates.py").read_bytes())
    reader = read_pinned(READBACK, original["reader_pin"])
    new_claim = dict(original)
    for name in ("original_standby_expected_end_beijing", "stage_readback_request"):
        new_claim.pop(name, None)
    new_claim.update(request=request, controller_pin=pin(controller), historical_scope=gates.OLD_M39,
                     original_standby=gates.LATEST_STEP, original_standby_name=gates.LATEST_LABEL,
                     observed_incumbent_receipt=pin(evidence), state="SOURCE_READY_WAIT_CURRENT_STANDBY_TERMINAL",
                     requires_readonly_current_custody=True, GPU_submitted=False)
    files = {**members, "encode_controller.py":controller, "readback.py":reader,
             "claim.json":(json.dumps(new_claim, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()}
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    output.mkdir(mode=0o700)
    for name, raw in files.items():
        with (output/name).open("xb") as stream:
            stream.write(raw)
    return {"request": request, "files": {name: pin(raw) for name, raw in files.items()},
            "target":gates.TARGET_NODE, "prior":gates.LATEST_STEP, "submitted":False}


def verified_publication(runtime, publication):
    if not re.fullmatch(r"[0-9a-f]{40}", publication):
        raise ValueError("an exact published source revision is required")
    source = READBACK.parent
    files = [HERE / "render.py", HERE / "gates.py", NEW_CLAIM,
             *(source / name for name in ("encode_controller.py", "contract.py",
                                         "encode_placement.py", "worker.py", "readback.py"))]
    git = ["git", "-c", "safe.directory="+REPO.as_posix(), "-C", str(REPO)]
    for path in files:
        relative = path.relative_to(REPO).as_posix()
        blob = subprocess.check_output([*git, "show", publication+":"+relative], stderr=subprocess.PIPE, timeout=8)
        if path.read_bytes() != blob:
            raise ValueError("published source differs: " + relative)
    controller = renew((source/"encode_controller.py").read_bytes(), (HERE/"gates.py").read_bytes())
    if (runtime/"claim.json").read_bytes() != NEW_CLAIM.read_bytes() or (runtime/"encode_controller.py").read_bytes() != controller:
        raise ValueError("frozen runtime is not derived from the published sources")


def wire(runtime, publication, output):
    """Prepare the bound stdin for a later authorized launch. This performs no send."""
    if not re.fullmatch(r"[0-9a-f]{40}", publication):
        raise ValueError("an exact published source revision is required")
    claim = (runtime/"claim.json").read_bytes()
    cfg = json.loads(claim)
    source = {name: b64encode(read_pinned(runtime/name, stamp)).decode("ascii")
              for name, stamp in cfg["source_pins"].items()}
    controller = read_pinned(runtime/"encode_controller.py", cfg["controller_pin"])
    payload = (json.dumps(dict(request=cfg["request"], publication=publication, claim_SHA256=pin(claim)["SHA256"],
                          sources=source, ordinary_exclusion_until_post=True),
                          sort_keys=True, allow_nan=False)+"\n").encode()
    if not 0 < len(payload) <= 96_000:
        raise ValueError("bounded M39 launch payload")
    with output.open("xb") as stream:
        stream.write(payload)
    carrier = output.with_suffix(".carrier.py")
    encoded = b64encode(controller).decode("ascii")
    script = ("from base64 import b64decode\nimport json,sys\n"
              + "source=b64decode(" + repr(encoded) + ",validate=True)\n"
              + "ns={'__name__':'m39_controller'}\nexec(compile(source,'<pinned M39 controller>','exec'),ns)\n"
              + "payload=sys.stdin.buffer.read(96001)\n"
              + "ns['need'](0<len(payload)<=96000,'EXACT_CONTROLLER_WIRE_SIZE')\n"
              + "result=ns['controlled'](json.loads(payload))\n"
              + "print(json.dumps(dict(request=REQUEST,business_request=result['request'],launcher=result),sort_keys=True))\n").encode()
    compile(script, carrier.name, "exec")
    with carrier.open("xb") as stream:
        stream.write(script)
    return {"request":cfg["request"], "stdin":pin(payload), "carrier":pin(script), "submitted":False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--request", default=None)
    build = sub.add_parser("payload")
    build.add_argument("--runtime", type=Path, required=True)
    build.add_argument("--publication", required=True)
    build.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        result = render(args.out, args.request or uuid4().hex)
    else:
        verified_publication(args.runtime, args.publication)
        result = wire(args.runtime, args.publication, args.out)
    print(json.dumps(result, sort_keys=True))
