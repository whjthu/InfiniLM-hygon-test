"""Render a V5-compatible keeper with a separate natural-vacancy authority route."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
V5 = REPO / "code/bw1000/training-gemma-usgs72-resume21-keeper-v5-mount"
PINS = {
    "HANDOFF.md": "82b627d712bb3580424735830c1f1db80518e3ef621331813cead84e60b0dfb1",
    "mount.inc.py": "5625bdc9ff44aaa4b748646d7417273845a9f91999d586354d6e616d7090d277",
    "render.py": "7dc2f3d8e0746d7d02592d13a647e8b9bf09cde05f3acc556b003ad02e76a18f",
    "test_local.py": "d4adca258e689384371f9d700b03a18fd2a13dca591012080fbbea1089ed38da",
}
RELEASE = '''        release = owner.document(args.release, grant["holder_release_SHA256"], 64 << 10)
        holder, released, shape = verify_release(release, owner, stage["port"], term, time.time())
        verify_holder_witness(release, grant, time.time())
        need(static_preflight["installed_epoch"] <= utc(holder[8]) + 1, "STATIC_HOST_PROOF_BEFORE_HOLDER_RELEASE")
        check_site(clock, controller, base, holder, released, None, query)'''
TYPED_RELEASE = '''        release_bytes, _ = owner.nofollow(args.release, 64 << 10, grant["holder_release_SHA256"])
        release = json.loads(release_bytes)
        holder, released, shape, provenance = select_release(
            release, grant, owner, stage["port"], term, time.time(), static_preflight)
        admission_site(clock, controller, base, holder, released, None, query, release, provenance)'''


def digest(raw):
    return sha256(raw).hexdigest()


def import_original():
    for name, wanted in PINS.items():
        if digest((V5 / name).read_bytes()) != wanted:
            raise ValueError("Pinned V5 derivation differs")
    spec = importlib.util.spec_from_file_location("original_mount_renderer", V5 / "render.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"V5 keeper anchor differs {old[:80]}")
    return text.replace(old, new, 1)


def files():
    original = import_original().deployment()
    helper = (HERE / "empty.inc.py").read_text(encoding="utf-8")
    source = original["keeper.py"].decode()
    edits = (
        ("def run_once(args, owner, base, query=run_query):", helper + chr(10) + "\n\n\ndef run_once(args, owner, base, query=run_query):"),
        (RELEASE, TYPED_RELEASE),
        ('        authority.mkdir(mode=0o700)\n        dispatch_sha',
         '        authority.mkdir(mode=0o700)\n        if provenance["custody_kind"] == EMPTY:\n'
         '            persist_custody(authority / "empty-custody.json", release_bytes)\n        dispatch_sha'),
        ('            holder_live_witness_SHA256=grant["holder_live_witness_SHA256"], epoch=clock.epoch))',
         '            epoch=clock.epoch, **provenance))'),
        ('            check_site(clock, controller, base, holder, released, pre_row, query)',
         '            admission_site(clock, controller, base, holder, released, pre_row, query, release, provenance)'),
        ('                       epoch=clock.epoch, deadline=clock.epoch + WHOLE, native_deadline=clock.epoch + INSIDE)',
         '                       epoch=clock.epoch, deadline=clock.epoch + WHOLE, native_deadline=clock.epoch + INSIDE,\n'
         '                       **provenance)'),
        ('            out = dict(request=REQUEST, dispatch_SHA256=dispatch_sha, correction_SHA256=CORRECTION_SHA,',
         '            out = dict(request=REQUEST, dispatch_SHA256=dispatch_sha, correction_SHA256=CORRECTION_SHA,\n'
         '                       custody_kind=provenance["custody_kind"],'),
        ('         "INDEPENDENT_EXACT_CORRECTION_WORKER_AUTHORITY")\n    pre =',
         '         "INDEPENDENT_EXACT_CORRECTION_WORKER_AUTHORITY")\n'
         '    kind = read_custody(data, run, authority, owner, clock, base, query)\n'
         '    need(outcome.get("custody_kind", LIVE) == kind, "INDEPENDENT_KEEPER_OUTCOME_CUSTODY_KIND")\n    pre ='),
        ('value = dict(request=REQUEST, passed=True, actual_updates=1, actual_forwards=32, rank_count=8,',
         'value = dict(request=REQUEST, passed=True, actual_updates=1, actual_forwards=32, rank_count=8,\n'
         '                 custody_kind=kind,'),
        ('for mode in ("start", "pre", "gpu", "post", "terminal"):',
         'for mode in ("start", "pre", "gpu", "post", "terminal", "vacancy"):'),
        ('"post": ("gpu-row-sha",), "terminal": ("outcome-sha",)}.get(mode, ()):',
         '"post": ("gpu-row-sha",), "terminal": ("outcome-sha",),\n'
         '                     "vacancy": ("holder-evidence", "holder-evidence-sha", "observation")}.get(mode, ()):'),
        ('name in ("grant", "release") else str', 'name in ("grant", "release", "holder-evidence") else str'),
        ('        else:\n            value, rc = physical_role(args, owner, base), 0',
         '        elif args.mode == "vacancy":\n            value, rc = vacancy_observer(args, owner, base), 0\n'
         '        else:\n            value, rc = physical_role(args, owner, base), 0'),
    )
    for old, new in edits:
        source = replace_once(source, old, new)
    compile(source, "keeper.py", "exec")
    deployed = {**original, "keeper.py": source.encode()}
    # Keep the original V5 handoff and its active-holder documentation as a member.
    deployed.pop("SOURCE_FILES.json")
    pins = {name: {"bytes": len(raw), "SHA256": digest(raw)} for name, raw in deployed.items()}
    manifest = (json.dumps(pins, sort_keys=True, indent=2) + "\n").encode()
    return {**deployed, "SOURCE_FILES.json": manifest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rendered = files()
    args.output.mkdir(mode=0o700)
    for name, raw in rendered.items():
        with (args.output / name).open("xb") as stream:
            stream.write(raw)
    print(digest(rendered["SOURCE_FILES.json"]))


if __name__ == "__main__":
    main()
