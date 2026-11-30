"""Build a new MiniCPM half-LR package with the recovered named-tensor identity."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
V1 = HERE.with_name("training-minicpm-off-5725-cp3-half-lr-v1")
V1_RENDER = "19264413dab65aee64d1962358732b4ed4e161cbf30a49aa80da87b21be8d612"
EVIDENCE = HERE.parents[2] / (
    "results/bw1000/2026-12-01/training-minicpm-cp2-372-tensors-original-step3-start-identity.json"
)
EVIDENCE_SHA = "3ae20b3086a9d55bdf4bd144f9d6a1937a0246b902d0e4f770be1221fb7a8f32"
FAILED_SCOPE = "f14005cbf7b24cfc9bc4b131ffb1e0bf"
V1_MANIFEST = "fc51ca226ee3c6e13d1b6c8cedcb98f970cc165a887fac5e9ba8670c2b7b6173"


def exact(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("EXACT_HALF_LR_PREDECESSOR_OR_IDENTITY_EVIDENCE")
    return data


def render():
    record = json.loads(exact(EVIDENCE, EVIDENCE_SHA))
    start, control = record["checkpoint"], record["control"]
    before = control["intent_file_SHA256"]
    named = start["named_tensor_SHA256"]
    if not (record["verified_named_start_matches_all_ranks"] is True
            and record["previous_candidate_request"] == FAILED_SCOPE
            and start["tensors"] == 372 and control["rank_count"] == 8
            and control["learning_rate"] == 4e-5 and named == control["before_named_SHA256"]
            and named != before):
        raise ValueError("EXACT_CP2_AND_ARCHIVED_ADAMW_START")

    script = V1 / "render.py"
    exact(script, V1_RENDER)
    original = runpy.run_path(str(script))
    exact(V1 / "half_lr.py", "f546fed5ba5ad29e9d93be27108a4248f3068e7bbcae577b5ccd18a5c8915a09")
    exact(V1 / "outcome.inc.py", "9e9e4c0d911ab9e1834e95bc5f4b11e5e10a7d6035083ef5e85008466e8ffe0c")
    files = original["render"]()
    if sha256(files.pop("SOURCE_FILES.json")).hexdigest() != V1_MANIFEST:
        raise ValueError("EXACT_FAILED_SCOPE_RUNTIME_BYTES")
    swap = original["swap"]
    for name in ("resume_callback.py", "resume_runtime.py"):
        source = swap(files[name].decode(), f'BASELINE_BEFORE = "{before}"',
                      f'BASELINE_BEFORE = "{named}"')
        compile(source, name, "exec")
        files[name] = source.encode()
    stage = swap(files["stage.py"].decode(), repr(original["BLOCKED"]),
                 repr((*original["BLOCKED"], FAILED_SCOPE)))
    compile(stage, "stage.py", "exec")
    files["stage.py"] = stage.encode()
    files["SOURCE_FILES.json"] = (json.dumps(
        {"files": {name: original["pin"](body) for name, body in files.items()}},
        sort_keys=True, separators=(",", ":")) + "\n").encode()
    return files, original["reader"]()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reader", required=True, type=Path)
    args = parser.parse_args()
    files, reader = render()
    args.out.mkdir(mode=0o700)
    for name, data in files.items():
        with (args.out / name).open("xb") as stream:
            stream.write(data)
    with args.reader.open("xb") as stream:
        stream.write(reader)
    print(json.dumps(dict(manifest_SHA256=sha256(files["SOURCE_FILES.json"]).hexdigest(),
                          runtime_members=len(files) - 1,
                          reader_SHA256=sha256(reader).hexdigest(), training_ready=False)))


if __name__ == "__main__":
    main()
