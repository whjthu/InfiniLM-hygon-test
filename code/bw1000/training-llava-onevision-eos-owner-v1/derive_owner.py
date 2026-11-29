"""Bind the exposed EOS worker to the exact prior one-DCU Slurm owner."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path


OWNER_SHA = "59071b1f898087a73e084dcd3e9ea477c8391eb709a65d11e913edebfb3ca79b"
WORKER_BINDINGS = {
    "REQUESTS": "a2d9b833f314f84457db3e491a9f2da7d704893f2a94d2a5200cb6b44552052a",
    "IMAGES": "a455bf06e3eb595f2eed698cd30624a124d9a89ef4146bb6e28a04bfc73eb8cc",
}


SOURCE = '''ORIGINAL_STAGE = ROOT / "incoming/llava-clevr-5000-val16-v4-7344da28bdbd-stage"
EOS_WORKER = ROOT / "incoming/llava-eos-runtime-v1-525aba137ee0"
EOS_MANIFEST = "da2ab2e18971314b5a96de4edd41b02b350a7d37af19cee45b03a13fae86fa39"
EXPOSED_NAME = "CLEVR_train_014344.png"
EXPOSED_PIN = "e0e9e1c96951283e0ce9db9bf220499301a6d7b147dd1221793157b8b8f0912b"
'''

NEW_STAGE = '''def staged(request, expected=None):
    target = stage_dir(request)
    raw = read(target / "stage.json", expected, 16 << 10)
    value = json.loads(raw)
    need(value == dict(request=request, host_SHA256=value.get("host_SHA256"),
                       worker_manifest_SHA256=EOS_MANIFEST, exposed_SHA256=EXPOSED_PIN,
                       requests_SHA256=REQUESTS, images_SHA256=IMAGES, GPU_GO=False), "EXACT_EOS_STAGE")
    need(re.fullmatch(r"[a-f0-9]{64}", value["host_SHA256"] or ""), "EXACT_EOS_HOST_PIN")
    read(target / "host.py", value["host_SHA256"], 128 << 10)
    source_dir(ORIGINAL_STAGE / "native", NATIVE_MANIFEST, NATIVE_SOURCE, NATIVE_WORKER)
    read(ORIGINAL_STAGE / "native/llava_clevr_cp25_reload.py", RELOAD)
    cache_proof(ORIGINAL_STAGE / "cache-proof.json")
    manifest = json.loads(read(EOS_WORKER / "SOURCE_FILES.json", EOS_MANIFEST, 16 << 10))
    need(set(manifest) == {"run_once.py", "eos_contract.py", "test_local.py", "HANDOFF.md"}, "EXACT_EOS_MANIFEST")
    for name in ("run_once.py", "eos_contract.py"):
        read(EOS_WORKER / name, manifest[name], 32 << 10)
    folder = target / "exposed"
    need({path.name for path in folder.iterdir()} == {EXPOSED_NAME}, "EXACT_EXPOSED_ONLY_MOUNT")
    need(len(read(folder / EXPOSED_NAME, EXPOSED_PIN, 193647)) == 193647, "EXACT_EXPOSED_EXTENT")
    return target, value, sha256(raw).hexdigest()
'''

TERMINAL = '''    folder = work / "eval/once"
    if not (folder / "result.json").is_file():
        return result
    seal_raw = read(folder / "result.json", limit=32 << 10)
    parsed = json.loads(seal_raw)
    need(parsed["request"] == request and parsed["planned_arms"] == 2
         and parsed["exposed_image_SHA256"] == EXPOSED_PIN and set(parsed["arms"]) == {"base", "cp25"}
         and parsed["heldout_inputs_opened"] == parsed["new_training_updates"] == parsed["scored_samples"] == 0,
         "EXACT_EXPOSED_PAIR_SEAL")
    rows = {}
    for arm, row in parsed["arms"].items():
        need(row.get("arm") == arm, "EXACT_ARM_BINDING")
        member = folder / (arm + "-eos.json")
        if row.get("outcome") == "MISSING":
            need(not member.exists(), "MISSING_ARM_HAS_RECORD")
        else:
            need(json.loads(read(member, limit=16 << 10)) == row and row["slot"] == 0,
                 "EOS_ARM_SEPARATE_READBACK")
        rows[arm] = row
    if roles["gpu"] is not None:
        need(parsed["step"] == roles["gpu"][0], "EOS_SEAL_WRONG_GPU_STEP")
    result.update(sealed=True, seal_SHA256=sha256(seal_raw).hexdigest(), arms=rows,
                  worker_failure=parsed["failure"])
    result["diagnostic_GO"] = (result["cleanup_verified"] and gpu is not None and gpu[2:4] == ["COMPLETED", "0:0"]
            and parsed["completed_diagnostic"] is True and parsed["model_loads"] == 1
            and parsed["paired_native_input_equal"] is True and parsed["adapter_tensors_verified"] == 504
            and all(row.get("outcome") not in ("ERROR", "MISSING") for row in rows.values()))
    return result
'''


def replace_once(value, before, after):
    if value.count(before) != 1:
        raise ValueError("exact frozen owner anchor differs")
    return value.replace(before, after, 1)


def replace_function(source, name, edit):
    node, = [item for item in ast.parse(source).body if isinstance(item, ast.FunctionDef) and item.name == name]
    lines = source.splitlines(keepends=True)
    start, end = node.lineno - 1, node.end_lineno
    return "".join(lines[:start]) + edit("".join(lines[start:end])) + "".join(lines[end:])


def derive(raw):
    if sha256(raw).hexdigest() != OWNER_SHA:
        raise ValueError("exact prior owner bytes required")
    source = raw.decode("utf-8")
    for name, pin in WORKER_BINDINGS.items():
        value, = [item for item in source.splitlines() if item.startswith(name + " = ")]
        source = replace_once(source, value, f'{name} = "{pin}"')
    source = replace_once(source, 'RESULTS = ROOT / "results"\n', 'RESULTS = ROOT / "results"\n' + SOURCE)
    source = replace_once(source, 'return "llava-clevr-5000-val16-v4-" + request[:12]',
                          'return "llava-clevr-eos-runtime-v1-" + request[:12]')
    source = replace_once(source, 'def binder(target):\n', 'def binder(target):\n    target = ORIGINAL_STAGE\n')
    source = replace_function(source, "staged", lambda _: NEW_STAGE)

    def guest(old):
        old = replace_once(old, '(target / "native", "/scope", "ro"), (target / "inputs", "/llava-blind", "ro"),',
                           '(ORIGINAL_STAGE / "native", "/native-v4", "ro"), (target / "exposed", "/exposed", "ro"),\n'
                           '            (EOS_WORKER, "/eos-diag", "ro"),')
        old = replace_once(old, '"/scope/native.py", "run", "--input", "/llava-blind", "--requests-sha", REQUESTS, "--images-sha",\n'
                           '            IMAGES,', '"/eos-diag/run_once.py", "--native-source", "/native-v4", "--input", "/exposed",')
        return replace_once(old, '"/scope/llava_clevr_cp25_reload.py"', '"/native-v4/llava_clevr_cp25_reload.py"')

    source = replace_function(source, "guest", guest)
    source = replace_once(source, 'b"/scope/native.py" in argv', 'b"/eos-diag/run_once.py" in argv')
    source = replace_function(source, "observe", lambda old: old.split('    folder = work / "eval/once"', 1)[0] + TERMINAL)
    source = source.replace('scoring_GO', 'diagnostic_GO').replace('planned=32', 'planned=2')
    source = replace_function(source, "stage", lambda _: 'def stage(args):\n    raise ValueError("EOS_STAGE_REQUIRES_PINNED_EXPOSED_PROJECTION")\n')
    ast.parse(source, feature_version=(3, 10))
    return source.encode("utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("owner", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    output = derive(args.owner.read_bytes())
    with args.output.open("xb") as f:
        f.write(output)
    print(sha256(output).hexdigest())


if __name__ == "__main__":
    main()
