"""Render the isolated seven-row CP10-to-20 worker and original native providers."""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.with_name("training-sdxl-seven-row-full-resume-v1")
BASE = "b73b26c8a45c70d1fb9eefc7ffc3516d2c9c3cd04500d9b4629fd6028e1204e6"
PINS = {"run.py": "58ebe4937dea3f694983bcb285593de32dc4143500f030552774dfe20179935b",
        "input_binding.py": "1e3b7a747bc4018ef078e3405e1b9b9053527ab9245cb1daa4b9f7f11d82783c"}
START_ANCHOR = '        phase = "continuous"'
END_ANCHOR = '    except BaseException as error:'


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Original seven-row source anchor differs")
    return text.replace(old, new, 1)


def sources():
    path = OLD / "render.py"
    original = path.read_bytes()
    if sha256(original).hexdigest() != BASE:
        raise ValueError("Original seven-row derivation differs")
    scope = {"__file__": str(path), "__name__": "_frozen_seven_row"}
    exec(compile(original, str(path), "exec"), scope)
    files = scope["render"]()
    for name, pin in PINS.items():
        if sha256(files[name]).hexdigest() != pin:
            raise ValueError("Original seven-row rendered source differs")
    source = files["run.py"].decode().replace("import input_binding as train4",
                  "import input_binding as train4\nimport compare_cp20 as cp\nimport stop_at_20 as stop")
    source = once(source, "    planned = 25 + (25 - args.resume_step)", "    planned = 10")
    source = once(source, "    except BaseException as error:\n        report_file", """    except BaseException as error:
        counters["observed_prefix_steps"] = cp.partial_steps(args.work / "resume/steps.ndjson")
        report_file""")
    source = once(source, "args.input, args.input_proof):", "args.input, args.input_proof, args.original, args.archive):")
    source = once(source, "         args.request[:12] not in train4.ORIGINAL_REQUESTS and",
                  '         args.request[:12] not in {*train4.ORIGINAL_REQUESTS, "ca9dab66b150"} and')
    source = once(source, "    args.work.mkdir(mode=0o700)", '''    need(args.original.is_absolute() and args.work.name == "once"
         and args.work == Path("/durable/once") and args.input_proof_sha == cp.INPUT,
         "EXACT_NEW_OUTPUT_AND_ARCHIVED_7_INPUTS")
    args.work.mkdir(mode=0o700)''')
    source = once(source, '        exec(compile(sources["sdxl_hip_common.py"], "sdxl_hip_common.py", "exec"), namespace)',
        '''        patched = stop.backend_patch(sources["sdxl_hip_common.py"])
        exec(compile(patched, "sdxl_hip_common.py", "exec"), namespace)''')
    start, end = source.index(START_ANCHOR), source.index(END_ANCHOR)
    source = source[:start] + '''        phase = "exact_original_cp10"
        archive = cp.original_archive(args.archive)
        need(pins == archive["native_result"]["source_SHA256"], "EXACT_ORIGINAL_5780_DERIVED_RUNTIME")
        source_checkpoint = cp.original_path(args.original, archive, 10)
        cp.original_path(args.original, archive, 20)
        old_ledger = cp.open_pin(args.original/"steps.ndjson", 2 << 20, archive["training_ledgers"]["continuous"]["file"])
        train4.check_updates(old_ledger, 1, 25, records)
        source_doc = checkpoint(helper, source_checkpoint, 10, pins, data)
        cursor_doc, cursor_state = cp.state(helper, source_checkpoint, 10)
        need(cursor_doc == source_doc and (cursor_state["data"]["epoch"], cursor_state["data"]["consumed"]) == (1, 3),
             "EXACT_CP10_CURSOR_RESTORES_AT_11")
        del cursor_state
        report_file(args.work / "stop-provenance.json", dict(nominal_step_horizon=25, stop_after=20,
                    derived_original_provider_SHA256=pins,
                    executed_trainer_SHA256=sha256(stop.trainer_patch(sources[TRAINER_FILE])).hexdigest(),
                    executed_backend_SHA256=sha256(patched).hexdigest(),
                    launch_bootstrap_SHA256=sha256(Path(stop.__file__).read_bytes()).hexdigest()))
        phase = "new_process_cp10_to20_only"
        resume = args.work / "resume"
        namespace["run_sdxl_training"](args.pipeline, dict(base, resume_from_checkpoint=str(source_checkpoint),
              stop_bootstrap=str(Path(stop.__file__).resolve())), resume, overlay)
        counters["resumed_updates"] = len(updates(resume, 11, 20, records))
        need({path.name for path in resume.glob("checkpoint-*")} == {"checkpoint-20"}, "ONLY_NEW_CP20")
        phase = "in_process_initial_comparison"
        result = cp.verify(args.original, resume, archive, helper, train4.check_updates, records)
        report_file(args.work / "result.json", dict(request=args.request, **result, input_rows=len(records),
                    input_receipt_SHA256=args.input_proof_sha, input_tree_SHA256=data["tree_sha256"],
                    independent_cpu_comparison_required=True))
        return 0 if result["passed"] else 2
''' + source[end:]
    source = once(source, '    launch.add_argument("--resume-step", type=int, choices=(20,), required=True)',
        '''    launch.add_argument("--resume-step", type=int, choices=(10,), required=True)
    launch.add_argument("--original", type=Path, required=True)
    launch.add_argument("--archive", type=Path, required=True)''')
    files["run.py"] = source.encode()
    files["owner.py"] = owner_source()
    for name in ("compare_cp20.py", "stop_at_20.py"):
        files[name] = (HERE / name).read_bytes()
    archive = HERE.parents[2] / "results/bw1000/2026-11-30/specialized-sdxl-seven-5780-native-25-and-cp20-recovery.json"
    files["archive.json"] = archive.read_bytes()
    if sha256(files["archive.json"]).hexdigest() != "c673a90e8b7c6c802744f5ec8bbb922d5cfafaf2b572300afa5eb066d740c84f":
        raise ValueError("Original .5780 outcome differs")
    for name, raw in files.items():
        compile(raw, name, "exec")
    return files



def owner_source():
    raw = (OLD / "owner.py").read_bytes()
    if sha256(raw).hexdigest() != "aa7631e83932efff0e32811814aca2498fb5282c7e2c691a864cce4ee58b4a43":
        raise ValueError("Original .5780 owner differs")
    text = raw.decode()
    text = once(text, '"run.py", "derive.py", "input_binding.py"}',
                '"run.py", "derive.py", "input_binding.py", "compare_cp20.py", "stop_at_20.py", "archive.json"}')
    text = once(text, 'if not re.fullmatch(r"[a-f0-9]{32}", request):',
                'if not re.fullmatch(r"[a-f0-9]{32}", request) or request.startswith("ca9dab66b150"):')
    text = once(text, "sdxl-seven-row-native-full25-", "sdxl-seven-row-native-cp10-to20-")
    text = once(text, '("1103606", "f13r1n19", 30, 20)', '("1103606", "f13r1n19", 10, 10)')
    text = once(text, '        mounts = (', '''        original = ROOT / "results/sdxl-seven-row-native-full25-ca9dab66b1504d869c9facdce00e8495/durable/once/continuous"
        mounts = (
            (original, original.as_posix(), "ro"),''')
    text = once(text, '"--resume-step", "20", "--work", "/durable/once"]',
                '"--resume-step", "10", "--original", str(original), "--archive", "/scope/archive.json", "--work", "/durable/once"]')
    text = once(text, '"sdxl-seven-full25-"', '"sdxl-seven-cp10to20-"')
    text = once(text, 'planned_updates=30)', 'planned_updates=10)')
    text = once(text, 'and (native["continuous_updates"], native["resumed_updates"]) == (25, 5)',
                'and (native["source_checkpoint_step"], native["final_step"], native["actual_updates"]) == (10, 20, 10)')
    text = once(text, 'and native["restored_full_state_exact"] and native["final_full_state_exact"]',
                'and native["restored_full_state_exact"] and native["independent_cpu_comparison_required"]')
    return text.encode()


def main():
    output = Path(sys.argv[1])
    files = sources()
    output.mkdir(mode=0o700)
    records = {name: {"bytes": len(raw), "SHA256": sha256(raw).hexdigest()} for name, raw in files.items()}
    manifest = (json.dumps(records, sort_keys=True, indent=2) + "\n").encode()
    for name, raw in {**files, "SOURCE_FILES.json": manifest}.items():
        with (output/name).open("xb") as stream:
            stream.write(raw)
    print(sha256(manifest).hexdigest())


if __name__ == "__main__":
    main()
