"""Reuse the pinned native two-arm renderer and the qualified one-card owner."""

from hashlib import sha256
from pathlib import Path

from roster import FAMILIES


HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / "training-sdxl-cc0-cp25-three-family-native-fp32-vae-v2"
RECENT = HERE.parent / "training-sdxl-seven-row-cp25-generation-v1"
ADAPTER = "a00dcd445824d5f7aab2b514489329ce43a8be76e4c442565052cf0d0e35b520"
PAIRS = 2 * len(FAMILIES)
SLOTS = 2 * PAIRS


def exact(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"Wrong frozen source {path.name}")
    return raw


def replace(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError(f"Missing exact source anchor {old!r}")
    return source.replace(old, new)


def build_plan():
    plan = exact(NATIVE / "plan.py", "fbd7c575e2bdbc582bcf306c72a989b6764c81e7eb1ccaf161c079ec6b7bb1a8").decode()
    start, end = plan.index("SCHEMA ="), plan.index("PIPE_SHA =")
    plan = plan[:start] + f"from roster import freeze\n\nCP25_SHA = {ADAPTER!r}\nCP25_BYTES = 11778368\n" + plan[end:]
    start, end = plan.index("def roster():"), plan.index("def read(")
    plan = plan[:start] + '''def roster():
    return freeze(digest, CONFIG, dict(step="1103606.5780", source_arm="continuous", SHA256=CP25_SHA, bytes=CP25_BYTES))


''' + plan[end:]
    start, end = plan.index("def frozen("), plan.index("def seal(")
    plan = plan[:start] + '''def frozen(path):
    raw = read(path, 24 << 10)
    value = roster()
    need(raw == wire(value) and len({row["seed"] for row in value["samples"]}) == value["planned_pairs"],
         "EXACT_PROSPECTIVE_PLAN")
    return value, digest(raw)


''' + plan[end:]
    plan = replace(plan, "for pair in range(6))", 'for pair in range(plan["planned_pairs"]))')
    plan = replace(plan, "planned_slots=12, planned_pairs=6,", 'planned_slots=plan["planned_slots"], planned_pairs=plan["planned_pairs"],')
    return replace(plan, "and paired == 6,", 'and paired == plan["planned_pairs"]\n                   and facts["model_loads"] == 1 and facts["actual_generation_calls"] == plan["planned_slots"],')


def build_native():
    native = exact(NATIVE / "native.py", "1bf9d122aef67e456b3e0d10b63be6b2741b5a6aa2730562c39c32c7e7aec163").decode()
    native = replace(native, "need, original_run, put", "need, put")
    native = replace(native, 'ADAPTER = "r33_cp25"', 'from checkpoint import checkpoint\n\nADAPTER = "seven_row_cp25"')
    native = replace(native, "and job.isdecimal() and number.isdecimal()", 'and job == "1103606" and number.isdecimal()')
    native = replace(native, 'owner["node"] == socket.gethostname().split(".")[0]', 'owner["node"] == socket.gethostname().split(".")[0] == "f13r1n19"')
    native = replace(native, "== 6, \"SIX_DISTINCT_ACTUAL_LATENTS\"", '== len(samples), "DISTINCT_ACTUAL_LATENTS"')
    native = replace(native, "args.r33_proof, args.pipeline", "args.training_proof, args.checkpoint_manifest, args.pipeline")
    a, b = native.index("    original_run(args.r33_proof)"), native.index("    asset_verifier(args.asset_source)")
    native = native[:a] + "    raw_adapter = checkpoint(args)\n" + native[b:]
    native = replace(native, '    return dict(active=ADAPTER,', '    need(len(live) == 1120, "EXACT_SEVEN_ROW_ADAPTER_INVENTORY")\n    return dict(active=ADAPTER,')
    native = replace(native, '    check.add_argument("--r33-proof", type=Path, required=True)\n', "")
    native = replace(native, '"plan", "r33-proof", "pipeline"', '"plan", "training-proof", "checkpoint-manifest", "pipeline"')
    native = replace(native, '    launch.add_argument("--request", required=True)',
                     '    launch.add_argument("--adapter-sha", required=True)\n'
                     '    launch.add_argument("--checkpoint-manifest-sha", required=True)\n'
                     '    launch.add_argument("--request", required=True)')
    native = replace(native, '        _, sha = frozen(args.plan)\n        original_run(args.r33_proof)', '        plan, sha = frozen(args.plan)')
    return replace(native, "planned_slots=12, planned_pairs=6,", 'planned_slots=plan["planned_slots"], planned_pairs=plan["planned_pairs"],')


def build_owner():
    owner = exact(RECENT / "owner.py", "8d8fce86a83ceb9adb294c1fb51d97f97c8a93a5c5e25ec78f6def7429ada2fa").decode()
    owner = replace(owner, "and six retained-input slots", "and prospective paired prompts")
    a, b = owner.index("OLD ="), owner.index("CKPT =")
    owner = owner[:a] + owner[b:]
    a, b = owner.index("SOURCES ="), owner.index("def need(")
    owner = owner[:a] + '''SOURCES = {"owner.py", "base_owner.py", "placement.py", "native.py", "checkpoint.py",
           "plan.py", "roster.py", "PLAN.json", "training-result.json"}


''' + owner[b:]
    owner = replace(owner, "sdxl-seven-cp25-six-", "sdxl-seven-prospective-", 2)
    owner = replace(owner, '("1103606", "f13r1n19", 6)', f'("1103606", "f13r1n19", {SLOTS})')
    owner = replace(owner, ', (OLD, "/original-2762", "ro")', "")
    owner = replace(owner, ', "--r33-proof", "/scope/r33-result.json"', "")
    owner = replace(owner, '"--original", "/original-2762", ', "")
    owner = replace(owner, "    import comparison\n", "")
    owner = replace(owner, 'planned_slots=6)', f'planned_slots={SLOTS})')
    owner = replace(owner, '        frozen, plan_sha = plan.frozen(root / "PLAN.json")\n        plan.original_run(root / "r33-result.json")',
                    '        frozen, plan_sha = plan.frozen(root / "PLAN.json")\n'
                    '        need(plan_sha == claim["source"]["PLAN.json"] and frozen["planned_slots"] == claim["planned_new_slots"],\n'
                    '             "Wrong prospective scope")')
    return replace(owner, '        _, old = comparison.original(OLD, frozen, plan_sha)\n        comparison.old_noise(OLD, frozen, old)\n', "")


def bundle():
    files = {"native.py": build_native().encode(), "owner.py": build_owner().encode(), "plan.py": build_plan().encode(),
             "roster.py": (HERE / "roster.py").read_bytes(),
             "checkpoint.py": exact(RECENT / "checkpoint.py", "3d3a1c3b681b61765c658c8e8dacb956a286afec94fb8b9b7e2f1e501fcfda07")}
    for name, raw in files.items():
        compile(raw, name, "exec")
    module = {"__name__": "prospective_plan"}
    exec(compile(files["plan.py"], "plan.py", "exec"), module)
    return dict(files, **{"PLAN.json": module["wire"](module["roster"]())})
