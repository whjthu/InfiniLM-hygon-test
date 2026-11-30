"""Apply the independently observed exact StepId selection to the frozen B10 owner."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE = HERE.with_name("training-hymotion-b10-first-update-owner-v1")
BASE_MANIFEST = "63887eb87a7b7a98e22bc0eb698c421bd08e1176a9f79663384d24f19264dbfc"
ARCHIVE = HERE.parents[2] / "results/bw1000/2026-11-30/training-hymotion-b10-6212-zero-card-selector-original-terminal.json"
ARCHIVE_SHA = "d9ce3009ebf68f546544954df4da795840c19918e507842a729cf019255e2b17"
SELECTOR_PROOF = "7634361da51f4e24aa0e8a1108e542a3"
SELECTOR_PROOF_SHA = "1d16321015c86539049333f4b63ff867d8ef58d4d3850ab124b70a1eb2720adb"
ORIGINAL_PRE_LOG = "0a59cbc8ba09801513a58ddb087d370b04d780f5f3e834dd4b05b9a985f1ca3f"
ORIGINAL_GPU_SCOPE = "b84752ce860b4c4eb2fbf8e08e7bedaf"
OLD = b'    selected = [fields(line) for line in query("scontrol", "show", "step", step, "--oneliner")]\n'
NEW = b'    rows = [fields(line) for line in query("scontrol", "show", "step", step, "--oneliner")]\n' \
      b'    selected = [row for row in rows if row.get("StepId") == step]\n'


def pin(raw):
    return dict(bytes=len(raw), SHA256=sha256(raw).hexdigest())


def exact(path, checksum):
    raw = path.read_bytes()
    if pin(raw)["SHA256"] != checksum:
        raise ValueError("EXACT_PUBLISHED_BASE_OR_CAUSAL_ARCHIVE")
    return raw


def render():
    terminal = json.loads(exact(ARCHIVE, ARCHIVE_SHA))
    audit = terminal["actual_controller_row_selection"]
    proof = audit["queries"]
    if (terminal["production_scope"] != ORIGINAL_GPU_SCOPE or
        terminal["original_failure"]["raw_pre_log_SHA256"] != ORIGINAL_PRE_LOG or
        terminal["original_failure"]["gpu_intent_exists"] is not False or
        terminal["counts"]["actual_GPU_steps"] != 0 or audit["request"] != SELECTOR_PROOF or
        any(proof[step]["returncode"] != 0 or proof[step]["returned_rows"] != 47 for step in
            ("1103606.6146", "1103606.6212", "1103606.987654")) or
        [row["StepId"] for row in proof["1103606.6146"]["exact"]] != ["1103606.6146"] or
        proof["1103606.6212"]["exact"] or proof["1103606.987654"]["exact"]):
        raise ValueError("EXACT_6212_CAUSAL_CONTROLLER_AND_ORIGINAL_TERMINAL")
    manifest = json.loads(exact(BASE / "SOURCE_FILES.json", BASE_MANIFEST))
    files = {}
    for name, stamp in manifest.items():
        raw = exact(BASE / name, stamp["SHA256"])
        if len(raw) != stamp["bytes"]:
            raise ValueError("EXACT_ORIGINAL_MEMBER_EXTENT")
        files[name] = raw
    if files["owner.py"].count(OLD) != 1:
        raise ValueError("EXACT_ORIGINAL_CONTROLLER_QUERY_ANCHOR")
    files["owner.py"] = files["owner.py"].replace(OLD, NEW, 1)
    compile(files["owner.py"], "owner.py", "exec")
    files["SOURCE_FILES.json"] = (json.dumps({name:pin(raw) for name, raw in files.items()},
                                           sort_keys=True, indent=2) + "\n").encode()
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    files = render()
    args.out.mkdir(mode=0o700)
    for name, raw in files.items():
        with (args.out / name).open("xb") as destination:
            destination.write(raw)
    print(json.dumps(dict(members=len(files)-1, manifest_SHA256=pin(files["SOURCE_FILES.json"])["SHA256"],
                          owner_SHA256=pin(files["owner.py"])["SHA256"], GPU_GO=False), sort_keys=True))


if __name__ == "__main__":
    main()
