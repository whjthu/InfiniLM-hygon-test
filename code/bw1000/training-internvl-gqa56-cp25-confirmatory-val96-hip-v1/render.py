"""Render a new confirmatory execution from exact, already qualified V3 functions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "training-domain-pilot-v1"
LABEL = "training-internvl-gqa56-cp25-confirmatory-val96-hip-v1"
FILES = {
    "internvl_gqa_val96.py": "8ea5dfa2ee1615e694faa6f402389e43ac55e5e0ccc7415ac25192cd5fbd970d",
    "internvl_gqa_val96_native.py": "58991d0149c458d14a1d1b8d54d8ec63892414269e96bcd5171bf7ac18f647eb",
    "internvl_gqa_val96_run.py": "215be401d41208c92bc063b9275615de95b781bf54b9f7d0d51a7d13b8fe8284",
    "internvl_gqa_miopen_home.py": "8bb74a51d200842edbdeb3cdb93e5f5264eeefa4efab41e985de61ecea522b61",
}
CP25 = "training-internvl-gqa56-cp3-to-cp25-swift-rebuilt-v2"
INV = "74d8681a3131065d398282e657f571d6ada19a13b8e69e3f210ab247b9f5937c"

def replace(source, before, after):
    if source.count(before) != 1:
        raise ValueError("Original source replacement differs: " + before[:70])
    return source.replace(before, after)

def literal(source, name, value):
    hits = re.findall(r"^" + name + r" = .*?$", source, re.M)
    if len(hits) != 1:
        raise ValueError(name)
    return replace(source, hits[0], f"{name} = {value}")

def cut(source, start, end, replacement):
    a = source.index(start)
    b = source.index(end, a + len(start))
    return source[:a] + replacement + source[b:]

def render(request):
    if not re.fullmatch("[0-9a-f]{32}", request) or request == "8a65a847659c47c497ebd8e1508a958b":
        raise ValueError("Fresh request required")
    result = {}
    for name, pin in FILES.items():
        raw = (BASE / name).read_bytes().replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != pin:
            raise ValueError("Original source SHA differs: " + name)
        result[name] = raw.decode()
    key = "internvl_gqa_val96.py"
    result[key] = literal(result[key], "PROMPTS_SHA", "'8ff40c84f5eaf2995234b834bd2c37353b6a6ec99d155f38af55738a15d9dc8f'")
    key = "internvl_gqa_val96_native.py"
    s = literal(result[key], "INPUT_SHA", "'b28894645f035dda3ccaeb27e6cfa606c7dfc3bbcbaf657d4c79d0f5f93eba38'")
    s = literal(s, "PROCESSED_INPUT_SHA", "'32e0424a4ef9446003fb7e805c84452ee8204e0efa16d2681427e6135a12855b'")
    s = replace(s, "1103606.4392", "1103606.5378")
    s = cut(s, "ADAPTER_PINS =", "VERSIONS =", f'''INVENTORY_SHA = {INV!r}
NATIVE_SHA = "13ef509956869b3addf62dfa9fb404d4276198f237251928292fdf589b7d8c29"


def adapter_pins(path):
    need(bool(os.statvfs(path).f_flag & os.ST_RDONLY), "CP25 inventory must be read-only")
    inventory = json.loads(experiment.read(path, 65536, INVENTORY_SHA))
    files = inventory["files"]
    names = ("adapter_config.json", "adapter_model.safetensors")
    need(inventory["step"] == 25 and inventory["native_schedule_steps"] == 25
         and type(files) is dict and len(files) == 17 and set(names) <= files.keys(),
         "Actual CP25 inventory differs")
    pins = {{}}
    for name in names:
        item = files[name]
        need(type(item["bytes"]) is int and item["bytes"] > 0
             and experiment.HEX.fullmatch(item["SHA256"]), "Exact adapter extent/digest required")
        pins[name] = (item["bytes"], item["SHA256"])
    return pins


''')
    s = replace(s, "ADAPTER_PINS.items()", 'adapter_pins(Path("/gqa-cp25-inventory.json")).items()')
    s = replace(s, '    before = {}\n    for name', '''    need(bool(os.statvfs(CHECKPOINT).f_flag & os.ST_RDONLY), "CP25 directory must be read-only")
    before = {}
    for name''')
    s = replace(s, "    arm_facts = {}", '''    named_saved = {name.removesuffix(".weight") + ".default.weight": value for name, value in state.items()}
    cp25 = fingerprint(named_saved)
    need((cp25["SHA256"], cp25["tensors"], cp25["floating_elements"], cp25["finite"]) ==
         (NATIVE_SHA, 504, 43_646_976, True), "Original CP25 named state differs")
    arm_facts = {}''')
    result[key] = s
    key = "internvl_gqa_val96_run.py"
    s = result[key]
    for name, value in {
        "REQUEST": repr(request), "LABEL": repr(LABEL),
        "INPUTS": 'R / "training-internvl-gqa56-cp25-confirmatory-val96-user-only-chunked-v2/input"',
        "INPUT_PROOF": 'R / "training-internvl-gqa56-cp25-confirmatory-val96-native-cpu-chunked-closure-v3/work/native.json"',
        "CHECKPOINT": f'R / "{CP25}/train/checkpoint-25"',
        "UPLOAD_PIN": "'4bf673f8e735e20e5d09f3fa27e92146607be56bfa61a10dfea45d3baa7373f6'",
    }.items():
        s = literal(s, name, value)
    s = replace(s, 'f"{WORK}:/gqa-run:rw"', 'f"{CHECKPOINT.parents[1] / \'checkpoint-25-files.json\'}:/gqa-cp25-inventory.json:ro",\n                 f"{WORK}:/gqa-run:rw"')
    s = replace(s, "from collections import Counter", "from collections import Counter\nfrom datetime import datetime, timezone")
    s = replace(s, 'result = subprocess.check_output(argv, text=True, timeout=10)', 'result = subprocess.check_output(argv, text=True, timeout=10,\n                                     env={**os.environ, "TZ": "UTC", "LC_ALL": "C"})')
    s = replace(s, '    confirm_submission(epoch)\n    need(socket', '''    confirm_submission(epoch)
    need(phase in {"prepare", "pre", "gpu", "post"}, "Unknown numbered stage")
    need(socket''')
    s = replace(s, '    available = inventory.snapshot(True)', '''    intent = read(WORK / "gpu-intent.json")
    need(intent["request"] == REQUEST and intent["epoch"] == epoch
         and intent["planned"] == {"base": 96, "domain25": 96}, "Exact one-shot GPU intent required")
    available = inventory.snapshot(True)''')
    s = cut(s, "def release_standby", "def merge_rank_predictions",
            (HERE / "guard.inc").read_text(encoding="utf-8") + "\n\n")
    s = cut(s, '    claim = read(WORK / "original-claim.json")\n    handoff', "        before = launch_phase", '''    since = time.monotonic()
    with (R / ".training80-dcu-standby.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare = root_released(epoch)
        save("gpu-intent.json", {"request": REQUEST, "epoch": epoch, "planned": {"base": 96, "domain25": 96},
                                 "resources": {"CPU": 48, "memory_MiB": 224000, "DCUs": 8}})
''')
    s = replace(s, '            if names:\n', '''            if names:
                need(len(names) == 1, "Ambiguous fresh GPU step")
''')
    s = replace(s, '        else:\n            raise RuntimeError("No authoritative GPU launch visibility under the original reservation")',
                '''        else:
            save("gpu-visibility-unknown.json", {"request": REQUEST, "label": LABEL + "-gpu"})
            child.wait(timeout=max(1, epoch + GPU_LIMIT - time.time() + 45))''')
    s = replace(s, '    need(terminal(rows) and rows[0][5] == NODE and "gres/dcu=8" in rows[0][6], "GPU accounting is unresolved")',
                '''    need(terminal(rows) and rows[0][5] == NODE and set(rows[0][6].split(",")) ==
         {"cpu=48", "gres/dcu=8", "mem=224000M", "node=1"}, "GPU accounting is unresolved")
    save("prediction-progress-before-post.json", prediction_denominator(rows[0][0], None, None))''')
    # Preserve post even when the strict successful-output merge may reject.
    s = cut(s, '    summary = merge_rank_predictions', '    outcome =', '''    summary = None
    merge_error = None
    if rc == 0 and rows[0][2:4] == ["COMPLETED", "0:0"]:
        try:
            summary = merge_rank_predictions(WORK, WORK / "predictions", rows[0][0], before["pci"])
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            merge_error = {"class": type(error).__name__, "message_SHA256": data.digest(str(error).encode())}
    save("prediction-denominator.json", prediction_denominator(rows[0][0], summary, merge_error))
''')
    s = replace(s, '    if phase != "controller":', '''    if phase == "prepare-controller":
        confirm_submission(epoch)
        return prepare_controller(epoch)
    if phase == "read-terminal":
        confirm_submission(time.time())
        return independent_terminal()
    if phase != "controller":''')
    result[key] = s
    content = {}
    for name, source in result.items():
        compile(source, name, "exec")
        content[name] = source.encode()
    return content

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    files = render(a.request)
    a.output.mkdir(mode=0o700)
    manifest = {"request": a.request, "files": {name: {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()}
                                                for name, raw in files.items()}}
    for name, raw in files.items():
        (a.output / name).write_bytes(raw)
    (a.output / "SOURCE.json").write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(sha256((a.output / "SOURCE.json").read_bytes()).hexdigest())
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
