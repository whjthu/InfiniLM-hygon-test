"""Render a narrow census correction over the exact installed V6 variant."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.with_name("training-gemma-usgs72-resume21-keeper-v6-empty") / "render.py"
PREVIOUS_RENDER_SHA256 = "d1ba32c846538965498119fe9f0050beac996c751c18f34573d9cbefae0757a4"
V6_SHA256 = "56869a2f0f4bbe31a7269b2e84b5c18f871a867518d85a7d7cbceb463eef610c"
CENSUS = HERE.parents[2] / "results/bw1000/2026-11-30/gemma-usgs72-v6-6043-vacancy-and-keeper-preintent-census.json"
CENSUS_ARCHIVE_SHA256 = "0042fed4ede1620f9c18e45857384a1800b18cb282bb0726f78cb046e908e7a0"


def digest(raw):
    return sha256(raw).hexdigest()


def once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"V6 anchor differs: {before[:60]}")
    return text.replace(before, after, 1)


def historical_rows():
    raw = CENSUS.read_bytes()
    if digest(raw) != CENSUS_ARCHIVE_SHA256:
        raise ValueError("EXACT_PUBLISHED_CENSUS_ARCHIVE")
    packet = json.loads(raw)
    if packet["expanded_membership_reconciliation"]["rows_on_target"] != 6:
        raise ValueError("EXACT_COMPLETE_ORIGINAL_CENSUS")
    return packet["expanded_membership_reconciliation"]["omitted_exact_row"], packet["vacancy"]["slurm"]


def previous_files():
    raw = PREVIOUS.read_bytes()
    if digest(raw) != PREVIOUS_RENDER_SHA256:
        raise ValueError("EXACT_PREVIOUS_RENDERER")
    spec = importlib.util.spec_from_file_location("gemma_v6_published", PREVIOUS)
    renderer = importlib.util.module_from_spec(spec)
    exec(compile(raw, str(PREVIOUS), "exec"), renderer.__dict__)
    deployed = renderer.files()
    old = deployed.pop("SOURCE_FILES.json")
    if digest(old) != V6_SHA256:
        raise ValueError("EXACT_PREVIOUS_DEPLOYMENT_MANIFEST")
    book = json.loads(old)
    if {name: {"SHA256": digest(raw), "bytes": len(raw)} for name, raw in deployed.items()} != book:
        raise ValueError("EXACT_PREVIOUS_DEPLOYMENT_MEMBERS")
    return deployed


def files():
    deployed = previous_files()
    helper = once((HERE / "v7.inc.py").read_text(encoding="utf-8"), "__EXACT_CENSUS_ROWS__", repr(historical_rows()))
    source = deployed["keeper.py"].decode()
    source = once(source, "def select_release(release,", helper + "\n\n\n\ndef select_release(release,")
    old_known = '''    known = release["known_zero_GRES_rows"]
    need(type(known) is list and len(known) <= 32 and all(type(row) is list and len(row) == 9 and
         all(type(field) is str for field in row) and row[5] == NODE and
         (row[2:4] == ["COMPLETED", "0:0"] or
          (row[0] == PARENT + ".5976" and row[2:4] == ["FAILED", "2:0"])) and
         set(tres(row[6])) == {"cpu", "mem", "node"} and tres(row[6])["node"] == "1" and'''
    new_known = '''    v7_predecessor(release, grant, post)
    known = release["known_zero_GRES_rows"]
    need(type(known) is list and len(known) <= 32 and all(type(row) is list and len(row) == 9 and
         all(type(field) is str for field in row) and v7_known_role(row) and'''
    source = once(source, old_known, new_known)
    source = once(source, '''        if NODE in hosts(row[5], clock, query):
            need(row[0] in accepted''', '''        nodes = hosts(row[5], clock, query)
        if NODE in nodes:
            v7_exact_multi_node(row, nodes)
            need(row[0] in accepted''')
    source = once(source, '''        if NODE in hosts(fields["NodeList"], clock, query):
            need(fields["State"] in base.slurm_accounting.TERMINAL and''',
        '''        nodes = hosts(fields["NodeList"], clock, query)
        if NODE in nodes:
            if int(match[1]) >= floor:
                v7_exact_controller(fields, nodes)
            need(fields["State"] in base.slurm_accounting.TERMINAL and''')
    source = once(source, 'args.observation != REQUEST,',
                  'args.observation not in (REQUEST, V7_PRIOR_OBSERVATION, V7_PRIOR_V6_ATTEMPT),')
    source = once(source, '''                 holder_owner_SHA256=pinned["holder_owner_SHA256"], holder_worker_SHA256=pinned["original_standby_SHA256"]["worker"])''',
        '''                 holder_owner_SHA256=pinned["holder_owner_SHA256"], holder_worker_SHA256=pinned["original_standby_SHA256"]["worker"],
                 previous_V6_pre_intent_failure=pinned["previous_V6_pre_intent_failure"],
                 dispatch_request=data["dispatch_request"])''')
    source = once(source, '''        admission_site(clock, controller, base, holder, released, None, query, release, provenance)
        private_grant''',
        '''        admission_site(clock, controller, base, holder, released, None, query, release, provenance)
        v7_unused_gpu_scope(provenance)
        private_grant''')
    compile(source, "keeper.py", "exec")
    deployed["keeper.py"] = source.encode()
    pins = {name: {"bytes": len(raw), "SHA256": digest(raw)} for name, raw in deployed.items()}
    manifest = (json.dumps(pins, sort_keys=True, indent=2) + "\n").encode()
    return {**deployed, "SOURCE_FILES.json": manifest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    deployed = files()
    args.output.mkdir(mode=0o700)
    for name, raw in deployed.items():
        with (args.output / name).open("xb") as out:
            out.write(raw)
    print(digest(deployed["SOURCE_FILES.json"]))


if __name__ == "__main__":
    main()
